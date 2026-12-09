"""Qwen3.5-4B 텍스트 모델의 LoRA PPO 파일럿. GPU 실행은 사용자 Slurm 제출로 한다."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import socket
import time
import uuid

import torch
from torch import nn
from peft import LoraConfig, get_peft_model
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import play_escape_qwen35 as runner
from escape_rewards import actual_escape
from escape_training_hints import TrainingHints
from escape_loop_reward import LoopRewardTracker
from escape_ppo_resume import (read_resume, restore_training, restore_rng, save_checkpoint,
                               read_policy_origin, restore_adapter)
from train_escape_ppo import (
    Episode as BaseEpisode, bootstrap_value, policy_stats,
    prepare_advantages as prepare_legacy_advantages, update_policy,
)

LORA_TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj_qkv",
                "in_proj_z", "in_proj_b", "in_proj_a", "out_proj"]


def attach_lora(base, rank):
    # 일반 attention 8층과 DeltaNet 24층을 모두 학습 대상으로 삼는다.
    targets = [name for name, module in base.named_modules()
               if isinstance(module, nn.Linear) and name.rsplit('.', 1)[-1] in LORA_TARGETS]
    for i, kind in enumerate(base.config.layer_types):
        prefix = f"model.layers.{i}.{'linear_attn' if kind == 'linear_attention' else 'self_attn'}."
        expected = 5 if kind == 'linear_attention' else 4
        if sum(name.startswith(prefix) for name in targets) != expected:
            raise ValueError(f"LoRA 대상 층 구성이 예상과 다릅니다: {prefix}")
    model = get_peft_model(base, LoraConfig(
        task_type="CAUSAL_LM", r=rank, lora_alpha=2 * rank, lora_dropout=0.,
        bias="none", target_modules=LORA_TARGETS))
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    if any(p.requires_grad and "lora_" not in name for name, p in model.named_parameters()):
        raise ValueError("원본 파라미터가 학습 가능 상태입니다")
    if any(isinstance(m, nn.Dropout) and m.p != 0 for m in model.modules()):
        raise ValueError("PPO 수집과 재계산에는 dropout=0이 필요합니다")
    return model, targets


class Episode(BaseEpisode):
    def __init__(self, game_path, episode_id=0, hint_stuck_turns=0, hint_window_turns=10,
                 eval_hints=False, loop_tracking=False, loop_penalty=0.,
                 loop_window=12, loop_visit_threshold=3):
        super().__init__(game_path)
        self.episode_id = episode_id
        self.hints = TrainingHints(runner.REPO_DIR / 'data/reference/key_log_1-1.txt',
                                   hint_stuck_turns, hint_window_turns) if hint_stuck_turns else None
        self.hint_count = 0
        self.hint_turns_seen = 0
        self.eval_hints = eval_hints
        if loop_tracking:
            self.tracker = LoopRewardTracker(self.game, loop_penalty, loop_window, loop_visit_threshold)

    def current_hint(self):
        return self.hints.active if self.hints else None

    def inputs(self, tokenizer, args):
        observation = self.game.describe()
        hint = self.current_hint()
        if hint:
            observation += '\n\n' + hint['text']
        messages, prompt, inputs, dropped = runner.prepare_inputs(
            tokenizer, observation, self.history, args.memory, args.context_limit,
            args.max_new_tokens, thinking=False)
        return observation, messages, prompt, inputs, dropped

    def summary(self):
        return dict(**super().summary(), episode_id=self.episode_id,
                    hint_count=self.hint_count, hint_turns_seen=self.hint_turns_seen,
                    received_hint=self.hint_turns_seen > 0,
                    loop_count=getattr(self.tracker, 'loop_count', 0))


def prepare_advantages(samples, bootstrap, args):
    # 시간 제한은 실패 terminal이 아니다. 리셋 전 관찰의 가치를 포함하되,
    # 다음 에피소드의 보상과 GAE는 넘어오지 않도록 경계를 끊는다.
    prepared = []
    for sample in samples:
        adjusted = dict(sample)
        if sample.get('truncated', False):
            if sample['terminal']:
                raise ValueError('실제 종료와 시간 제한이 동시에 지정됐습니다')
            adjusted['reward'] += args.gamma * sample['timeout_value']
            adjusted['terminal'] = True
        prepared.append(adjusted)
    std = prepare_legacy_advantages(prepared, bootstrap, args)
    for original, adjusted in zip(samples, prepared):
        original['advantages'] = adjusted['advantages']
        original['returns'] = adjusted['returns']
    return std


def episode_end_reason(episode, args):
    if actual_escape(episode.game):
        return 'actual_escape'
    if args.episode_turns and episode.turn >= args.episode_turns:
        return 'episode_limit'
    return None


def new_training_episode(game_path, args, episode_id):
    return Episode(game_path, episode_id, args.hint_stuck_turns, args.hint_window_turns,
                   **episode_reward_options(args))


def episode_reward_options(args):
    return {key: getattr(args, key, default) for key, default in dict(
        loop_tracking=False, loop_penalty=0., loop_window=12, loop_visit_threshold=3).items()}


def collect_training_rollout(model, head, tokenizer, generation, episode, args,
                             write_log, game_path, update, training_episodes, end_segment=False):
    samples = []
    for rollout_index in range(args.rollout_turns):
        ended = episode_end_reason(episode, args)
        if ended:
            finished = dict(**episode.summary(), end_reason=ended)
            training_episodes.append(finished)
            write_log('training_episode_end', **finished)
            episode = new_training_episode(game_path, args, episode.episode_id + 1)
        sample = collect_turn(model, head, tokenizer, generation, episode,
                              args, write_log, 'train', args.seed, update, training=True)
        truncated = episode_end_reason(episode, args) == 'episode_limit'
        segment_truncated = (end_segment and rollout_index == args.rollout_turns - 1
                             and not sample['terminal'] and not truncated)
        truncated = truncated or segment_truncated
        sample.update(truncated=truncated, episode_id=episode.episode_id,
                      episode_turn=episode.turn - 1)
        if segment_truncated:
            sample['segment_truncated'] = True
        if truncated:
            sample['timeout_value'] = bootstrap_value(model, head, tokenizer, episode, args)
            write_log('time_limit', episode_id=episode.episode_id, turns=episode.turn,
                      timeout_value=sample['timeout_value'], segment_limit=segment_truncated)
        samples.append(sample)
    return samples, episode


def collect_turn(model, value_head, tokenizer, generation, episode, args,
                 write_log, phase, seed, update=None, training=False):
    observation, messages, prompt, inputs, dropped = episode.inputs(tokenizer, args)
    hint = episode.current_hint()
    if hint:
        if not training and not episode.eval_hints:
            raise ValueError('무힌트 평가에는 힌트를 사용할 수 없습니다')
        episode.hint_turns_seen += 1
        if episode.hints.remaining == episode.hints.window_turns:
            episode.hint_count += 1
            write_log('hint', phase=phase, episode_id=episode.episode_id,
                      turn=episode.turn, **hint)
    prompt_tokens = inputs['input_ids'].shape[1]
    tick = time.monotonic()
    model.eval()
    sample = None
    with torch.no_grad():
        output = model.generate(**inputs.to('cuda'), generation_config=generation)
        response = output[0, prompt_tokens:].tolist()
        if not response:
            raise ValueError("생성 응답이 비어 있습니다")
        decoded = runner.decode_response(tokenizer, response, generation)
        if training:
            old, values = policy_stats(model, value_head, output, len(response), args.temperature)
            with model.disable_adapter():
                reference, _ = policy_stats(model, value_head, output, len(response),
                                            args.temperature, with_values=False)
            sample = dict(input_ids=output.detach().cpu(), old_log_probs=old.detach().cpu(),
                          ref_log_probs=reference.detach().cpu(), old_values=values.detach().cpu())
    react = getattr(episode, 'react_to_output', runner.react_to_output)
    result = react(episode.game, decoded['output_without_eos'],
                                    truncated=decoded['generation_truncated'], thinking=False)
    scored = episode.tracker.score(episode.game, result)
    if result['action_outcome'] == 'memo' and (scored['reward'] != 0 or scored['new_progress_count']):
        raise ValueError('메모 조회는 보상과 환경 진전을 만들 수 없습니다')
    if result['engine_error'] and not result['target_errors']:
        raise RuntimeError(result['feedback'])
    # 실행기와 보상기가 모두 actual_escape를 기록하므로 하나의 사전으로 합친다.
    if result['actual_escape'] != scored['actual_escape']:
        raise ValueError("탈출 판정이 일치하지 않습니다")
    write_log('step', phase=phase, seed=seed, update=update, turn=episode.turn,
              episode_id=episode.episode_id, hint=hint,
              episode_received_hint=episode.hint_turns_seen > 0,
              observation=observation, input_messages=messages,
              prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
              input_token_ids=output[0, :prompt_tokens].tolist(), response_token_ids=response,
              input_tokens=prompt_tokens, dropped_history_turns=dropped,
              generated_tokens=len(response), seconds=round(time.monotonic() - tick, 3),
              **decoded, **{**result, **scored})
    episode.history.append(dict(position=result['scene_before'], action=result['action'],
                                parse_error=result['parse_error'], feedback=result['feedback']))
    episode.counts[result['action_outcome']] += 1
    episode.total_reward += scored['reward']
    print(f"{phase} update={update} episode={episode.episode_id} turn={episode.turn} "
          f"hint={hint is not None} action={result['action']} "
          f"outcome={result['action_outcome']} reward={scored['reward']:.2f}", flush=True)
    episode.turn += 1
    if training:
        sample.update(reward=scored['reward'], terminal=scored['actual_escape'])
    if episode.hints:
        episode.hints.observe(result, scored)
    return sample


def evaluate(model, value_head, tokenizer, generation, args, write_log, game_path, phase,
             episode_factory=None):
    summaries = []
    episode_factory = episode_factory or Episode
    for seed in args.eval_seeds:
        torch.manual_seed(seed)
        use_hints = getattr(args, 'eval_hints', False)
        episode = episode_factory(game_path, hint_stuck_turns=args.hint_stuck_turns if use_hints else 0,
                          hint_window_turns=args.hint_window_turns if use_hints else 10,
                          eval_hints=use_hints, **episode_reward_options(args))
        for _ in range(args.eval_turns):
            collect_turn(model, value_head, tokenizer, generation, episode, args,
                         write_log, phase, seed)
            if actual_escape(episode.game):
                break
        summary = dict(phase=phase, seed=seed, evaluation_hints=use_hints, **episode.summary())
        summaries.append(summary)
        write_log('evaluation', **summary)
    return summaries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    integer_defaults = dict(updates=8, rollout_turns=32, eval_turns=200, seed=42,
                            max_new_tokens=256, context_limit=4096, memory=10,
                            ppo_epochs=2, minibatch_turns=4, lora_rank=8,
                            episode_turns=0, hint_stuck_turns=0, hint_window_turns=10,
                            loop_window=12, loop_visit_threshold=3)
    float_defaults = dict(temperature=.7, learning_rate=1e-5, value_learning_rate=1e-4,
                          gamma=.99, gae_lambda=.95, clip=.2, value_clip=.2,
                          value_coef=.5, kl_coef=.01, target_kl=.02, max_grad_norm=1.,
                          loop_penalty=0.)
    for key, value in integer_defaults.items():
        parser.add_argument('--' + key, type=int, default=value,
                            help='이번 실행에서 추가할 업데이트 수' if key == 'updates' else None)
    for key, value in float_defaults.items():
        parser.add_argument('--' + key, type=float, default=value)
    parser.add_argument('--eval_seeds', type=int, nargs='+', default=[101, 202])
    parser.add_argument('--log_dir', type=Path,
                        default=Path('/mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--init_policy', type=Path, help='정책만 복사하고 가치 함수/optimizer를 초기화')
    parser.add_argument('--eval_hints', action='store_true', help='평가에도 학습과 동일한 힌트 제공')
    parser.add_argument('--loop_tracking', action='store_true', help='순환 이동 탐지 및 설정한 감점 적용')
    parser.add_argument('--segment_reset_end', action='store_true',
                        help='분할 실행의 마지막 게임을 시간 제한으로 마쳐 다음 구간에서 새 게임 시작')
    parser.add_argument('--resume', type=Path, help='종료된 에피소드 경계의 checkpoint_NNN 경로')
    parser.add_argument('--resume_smoke', action='store_true',
                        help='재개 설정을 유지하고 추가 1업데이트·전후 2턴 평가만 검증')
    args = parser.parse_args(argv)
    if args.init_policy and args.resume:
        parser.error('--init_policy와 --resume은 함께 사용할 수 없습니다')
    if args.loop_penalty != 0:
        args.loop_tracking = True
    if not -.05 <= args.loop_penalty <= 0 or args.loop_window < 3 or not 2 <= args.loop_visit_threshold <= args.loop_window:
        parser.error('순환 이동 감점은[-0.05,0], window>=3, 방문 기준은[2,window]여야 합니다')
    if args.eval_hints and not args.hint_stuck_turns:
        parser.error('--eval_hints에는 양수 --hint_stuck_turns가 필요합니다')
    if args.resume and args.smoke:
        parser.error('재개 검증은 --smoke 대신 --resume_smoke를 사용하세요')
    if args.resume_smoke:
        if not args.resume:
            parser.error('--resume_smoke에는 --resume이 필요합니다')
        args.updates, args.eval_turns, args.eval_seeds = 1, 2, [101]
    if args.smoke:
        args.updates, args.rollout_turns, args.eval_turns = 1, 2, 2
        args.eval_seeds = [101]
        args.max_new_tokens, args.context_limit, args.minibatch_turns = 64, 2048, 2
        if args.hint_stuck_turns:
            # 힌트 검증에서는 두 개의 짧은 에피소드와 수집 도중의 경계를 확인한다.
            args.rollout_turns, args.episode_turns = 8, 4
            args.hint_stuck_turns, args.hint_window_turns = 1, 1
            if args.eval_hints:
                args.eval_turns = 8
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU 학습은 Slurm에서만 실행합니다')
    if any(getattr(args, key) <= 0 for key in
           ('updates', 'rollout_turns', 'eval_turns', 'ppo_epochs', 'minibatch_turns', 'lora_rank')):
        parser.error('반복 횟수와 rank는 양수여야 합니다')
    if args.episode_turns < 0 or args.hint_stuck_turns < 0 or args.hint_window_turns <= 0:
        parser.error('에피소드·힌트 설정을 확인하세요')
    if args.hint_stuck_turns and args.hint_window_turns > args.hint_stuck_turns:
        parser.error('힌트 노출 길이는 무진전 기준보다 길 수 없습니다')
    if not 0 < args.max_new_tokens < args.context_limit <= 8192 or args.memory < 0:
        parser.error('문맥·출력·이력 설정을 확인하세요')
    if not 0 < args.temperature <= 2 or not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        parser.error('temperature 또는 GAE 설정을 확인하세요')
    if any(not 0 <= s < 2**32 for s in [args.seed, *args.eval_seeds]):
        parser.error('seed 범위는 [0, 2**32)입니다')
    if any(getattr(args, k) <= 0 for k in ('learning_rate', 'value_learning_rate', 'clip',
           'value_clip', 'target_kl', 'max_grad_norm')) or args.kl_coef < 0 or args.value_coef < 0:
        parser.error('학습률 또는 손실 설정을 확인하세요')
    return args


def archive_sources(root, game_path):
    sources = root / 'source'
    hashes = {}
    paths = [runner.PROJECT_DIR / name for name in (
        'train_escape_ppo_qwen35.py', 'run_escape_ppo_qwen35.sh', 'test_escape_ppo_qwen35.py',
        'train_escape_ppo.py', 'test_escape_ppo.py', 'test_escape_qwen35.py',
        'ppo_core.py', 'escape_rewards.py', 'play_escape_qwen35.py',
        'play_escape_deepseek.py', 'qwen35_env/pyproject.toml', 'qwen35_env/uv.lock',
        'PPO_QWEN35_PILOT.md', 'escape_training_hints.py', 'test_escape_training_hints.py',
        'run_escape_ppo_qwen35_hints.sh', 'PPO_QWEN35_HINTS.md',
        'escape_ppo_resume.py', 'test_escape_ppo_resume.py', 'escape_loop_reward.py',
        'test_escape_loop_reward.py', 'PPO_QWEN35_REWARD_COMPARE.md',
        'run_escape_ppo_qwen35_reward.sh', 'run_escape_ppo_qwen35_reward_dev.sh',
        'submit_escape_ppo_reward_dev.sh', 'test_escape_reward_dev.py')]
    paths.append(runner.REPO_DIR / 'data/reference/key_log_1-1.txt')
    paths += [game_path, *sorted((runner.REPO_DIR / 'src/env').rglob('*.py'))]
    for path in paths:
        relative = path.relative_to(runner.PROJECT_DIR)
        target = sources / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, target)
        hashes[str(relative)] = hashlib.sha256(path.read_bytes()).hexdigest()
    return hashes


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('Slurm 할당에서 GPU를 찾을 수 없습니다')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    path = snapshot_download(repo_id=runner.MODEL_ID, revision=runner.REVISION,
                             cache_dir=runner.CACHE_DIR, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    game_path = runner.REPO_DIR / 'data/game1-1-easy.yaml'
    run_id = runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    root = args.log_dir / run_id
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(
        run_id=run_id, model=runner.MODEL_ID, revision=runner.REVISION, game='game1-1-easy',
        settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        source_sha256=archive_sources(root, game_path), instruction=runner.USER_INSTRUCTION,
        packages=runner.package_versions(), reward=new_training_episode(game_path, args, 0).tracker.settings(),
        slurm_job_id=os.environ['SLURM_JOB_ID'], node=socket.gethostname(),
        gpu=torch.cuda.get_device_name(), thinking=False,
        algorithm='token PPO; prompt excluded; gamma/lambda only between game turns',
        horizon='actual escape terminal; time limits bootstrap pre-reset observation and cut GAE',
        hints='location/target only; no answer command, password or forced environment action',
        evaluation=('same hints as training' if args.eval_hints else 'no hints') +
                   '; paired seeds on training game; no held-out game; no generalization claim')
    policy_origin = read_policy_origin(args.init_policy, manifest) if args.init_policy else None
    resume_state, resume_info = (read_resume(args.resume, manifest, args.resume_smoke)
                                 if args.resume else (None, None))
    if resume_info:
        policy_origin = resume_info.get('policy_origin')
    start_update = resume_info['completed_updates'] if resume_info else 0
    initial_turns = resume_info['completed_train_turns'] if resume_info else 0
    manifest.update(resume=resume_info, policy_origin=policy_origin, initial_train_turns=initial_turns,
                    planned_total_train_turns=initial_turns + args.updates * args.rollout_turns)
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('Qwen3.5 PPO run:', root, flush=True)
    began = time.monotonic()
    before, after, updates, training_episodes = [], [], [], []
    completed_turns, completed_updates = initial_turns, start_update
    reason = 'error'

    def stop_handler(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, stop_handler)
    with (root / 'events.jsonl').open('x') as stream:
        def write_log(event, **fields):
            stream.write(json.dumps(dict(event=event, timestamp_kst=runner.now(), **fields),
                                    ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
        write_log('start', **manifest)
        try:
            base, audit = runner.load_text_model(path)
            model, targets = attach_lora(base, args.lora_rank)
            head = nn.Linear(base.config.hidden_size, 1).to('cuda', dtype=torch.float32)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            parameters = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW([
                dict(params=parameters, lr=args.learning_rate),
                dict(params=head.parameters(), lr=args.value_learning_rate),
            ], eps=1e-5, weight_decay=0.)
            if resume_state is not None:
                restore_training(model, head, optimizer, args.resume, resume_state)
                write_log('resume_loaded', **resume_info)
            elif policy_origin:
                restore_adapter(model, args.init_policy)
                if optimizer.state or any(torch.count_nonzero(p).item() for p in head.parameters()):
                    raise ValueError('새 보상 실험의 optimizer/가치 함수가 초기화되지 않았습니다')
                write_log('policy_initialized', **policy_origin,
                          optimizer_state_count=len(optimizer.state), value_head_nonzero=0)
            generation = runner.make_generation_config(tokenizer, base, dict(
                max_new_tokens=args.max_new_tokens, do_sample=True, temperature=args.temperature,
                top_p=1., top_k=0, num_beams=1, repetition_penalty=1., use_cache=True))
            write_log('model_ready', loading_info=audit, lora_targets=targets,
                      trainable_parameters=sum(p.numel() for p in parameters),
                      generation=generation.to_dict())
            before = evaluate(model, head, tokenizer, generation, args, write_log, game_path, 'before')
            if resume_state is not None:
                restore_rng(resume_state)
                del resume_state
                write_log('resume_rng_restored', next_update=start_update,
                          next_episode_id=resume_info['next_episode_id'])
            else:
                torch.manual_seed(args.seed)
                random.seed(args.seed)
            episode = new_training_episode(
                game_path, args, resume_info['next_episode_id'] if resume_info else 0)
            for update in range(start_update, start_update + args.updates):
                samples, episode = collect_training_rollout(
                    model, head, tokenizer, generation, episode, args,
                    write_log, game_path, update, training_episodes,
                    end_segment=args.segment_reset_end and update == start_update + args.updates - 1)
                bootstrap = (0.0 if samples[-1]['terminal'] or samples[-1].get('truncated')
                             else bootstrap_value(model, head, tokenizer, episode, args))
                print(f'PPO update={update} started; collected={(update + 1) * args.rollout_turns}',
                      flush=True)
                std = prepare_advantages(samples, bootstrap, args)
                stats = update_policy(model, head, optimizer, samples, args, write_log, update)
                stats.update(update=update, advantage_std=std, bootstrap=bootstrap,
                             collected_train_turns=(update + 1) * args.rollout_turns,
                             task_reward=sum(s['reward'] for s in samples),
                             sampled_reference_kl=float(torch.cat([
                                 s['old_log_probs'] - s['ref_log_probs'] for s in samples]).mean()))
                updates.append(stats)
                write_log('update', **stats)
                if not stats['optimizer_steps'] or not stats['adapter_delta_l2'] > 0:
                    raise RuntimeError('LoRA 파라미터가 갱신되지 않았습니다. 로그를 확인하세요')
                checkpoint = save_checkpoint(root, model, head, optimizer, samples, update,
                                             (update + 1) * args.rollout_turns)
                completed_turns = (update + 1) * args.rollout_turns
                completed_updates = update + 1
                write_log('checkpoint', update=update, path=str(checkpoint))
                print('Update:', json.dumps(stats), flush=True)
                del samples
            finished = dict(**episode.summary(), end_reason=episode_end_reason(episode, args) or
                            ('segment_limit' if args.segment_reset_end else 'training_budget'))
            training_episodes.append(finished)
            write_log('training_episode_end', **finished)
            if args.smoke and args.hint_stuck_turns:
                if (len(training_episodes) < 2
                        or not any(e['hint_turns_seen'] for e in training_episodes)
                        or not any(e['end_reason'] == 'episode_limit' for e in training_episodes)):
                    raise RuntimeError('힌트 smoke에서 힌트 노출과 에피소드 리셋을 확인하지 못했습니다')
            after = evaluate(model, head, tokenizer, generation, args, write_log, game_path, 'after')
            if args.smoke and args.eval_hints:
                if not all(any(e['hint_turns_seen'] for e in phase) for phase in (before, after)):
                    raise RuntimeError('힌트 평가 smoke에서 전후 힌트 노출을 확인하지 못했습니다')
            reason = 'completed'
        except KeyboardInterrupt:
            reason = 'interrupted'
            raise SystemExit(130)
        except Exception as error:
            write_log('error', error_type=type(error).__name__, message=str(error))
            raise
        finally:
            summary = dict(reason=reason, before=before, after=after, updates=updates,
                           resume=resume_info, policy_origin=policy_origin, initial_train_turns=initial_turns,
                           completed_train_turns=completed_turns,
                           additional_train_turns=completed_turns - initial_turns,
                           completed_updates=completed_updates,
                           training_episodes=training_episodes,
                           peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                           peak_gpu_reserved_gib=torch.cuda.max_memory_reserved() / 2**30,
                           elapsed_seconds=time.monotonic() - began,
                           note='동일 게임의 작은 파일럿. 일반화나 보상 해킹 방지를 입증하지 않는다.')
            (root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            write_log('end', **summary)


if __name__ == '__main__':
    main()
