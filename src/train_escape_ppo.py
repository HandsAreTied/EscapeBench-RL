"""R1-Distill 1.5B의 단일 GPU LoRA PPO 파일럿. 실행과 결과는 NAS에 보존한다."""

import argparse
from collections import Counter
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

import peft
from peft import LoraConfig, get_peft_model
import torch
from torch import nn
import transformers
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig
from huggingface_hub import snapshot_download

import play_escape_deepseek as runner
from escape_rewards import RewardTracker, actual_escape
from ppo_core import ppo_losses, sampled_log_probs, token_gae


def policy_stats(model, value_head, input_ids, response_length, temperature, with_values=True):
    # 마지막 응답 토큰을 예측한 위치까지 사용하며 프롬프트 손실은 제외한다.
    output = model(input_ids=input_ids, attention_mask=torch.ones_like(input_ids),
                   use_cache=False, output_hidden_states=with_values,
                   logits_to_keep=response_length + 1, return_dict=True)
    logits = output.logits[0, :-1]
    targets = input_ids[0, -response_length:]
    log_probs = sampled_log_probs(logits, targets, temperature)
    values = None
    if with_values:
        hidden = output.hidden_states[-1][0, -(response_length + 1):-1].float()
        values = value_head(hidden).squeeze(-1)
    return log_probs, values


def prepare_advantages(samples, bootstrap, args):
    reward_list, value_list, discount_list, trace_list = [], [], [], []
    for sample in samples:
        # 원본 정책에 대한 표본 log-ratio KL 비용과 환경 보상을 분리해 저장한다.
        rewards = -args.kl_coef * (sample['old_log_probs'] - sample['ref_log_probs'])
        rewards = rewards.clone()
        rewards[-1] += sample['reward']
        discounts = torch.ones_like(rewards)
        traces = torch.ones_like(rewards)
        discounts[-1] = 0.0 if sample['terminal'] else args.gamma
        traces[-1] = args.gae_lambda
        reward_list.append(rewards)
        value_list.append(sample['old_values'])
        discount_list.append(discounts)
        trace_list.append(traces)
    advantage, returns = token_gae(torch.cat(reward_list), torch.cat(value_list),
                                   torch.cat(discount_list), torch.cat(trace_list), bootstrap)
    raw_std = advantage.std(unbiased=False)
    advantage = (advantage - advantage.mean()) / raw_std.clamp_min(1e-8)
    offset = 0
    for sample in samples:
        size = len(sample['old_values'])
        sample['advantages'] = advantage[offset:offset + size]
        sample['returns'] = returns[offset:offset + size]
        offset += size
    return float(raw_std)


def update_policy(model, value_head, optimizer, samples, args, write_log, update):
    model.train()
    value_head.train()
    parameters = [p for p in model.parameters() if p.requires_grad] + list(value_head.parameters())
    trainable = {name: p.detach().cpu().clone() for name, p in model.named_parameters() if p.requires_grad}
    records = []
    stop = False
    for epoch in range(args.ppo_epochs):
        order = list(range(len(samples)))
        random.shuffle(order)
        for start in range(0, len(order), args.minibatch_turns):
            batch = [samples[i] for i in order[start:start + args.minibatch_turns]]
            total_tokens = sum(len(sample['old_values']) for sample in batch)
            optimizer.zero_grad(set_to_none=True)
            stats = Counter()
            for sample in batch:
                ids = sample['input_ids'].to('cuda')
                size = len(sample['old_values'])
                log_probs, values = policy_stats(model, value_head, ids, size, args.temperature)
                old, old_value, advantage, returns = [sample[key].to('cuda') for key in
                    ('old_log_probs', 'old_values', 'advantages', 'returns')]
                policy, value, kl, fraction = ppo_losses(
                    log_probs, old, values, old_value, advantage, returns,
                    args.clip, args.value_clip)
                loss = policy + args.value_coef * value
                if not torch.isfinite(loss):
                    raise FloatingPointError('Nonfinite PPO loss')
                # 수집 당시 정책에서 크게 벗어난 배치는 업데이트하지 않는다.
                if float(kl) > args.target_kl:
                    stop = True
                    write_log('kl_early_stop', update=update, epoch=epoch, approx_kl=float(kl))
                    break
                weight = size / total_tokens
                (loss * weight).backward()
                stats.update({key: float(val.detach()) * weight for key, val in
                              [('policy_loss', policy), ('value_loss', value),
                               ('approx_kl', kl), ('clip_fraction', fraction)]})
                del ids, log_probs, values, old, old_value, advantage, returns, policy, value, loss
            if stop:
                optimizer.zero_grad(set_to_none=True)
                break
            norm = torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm,
                                                  error_if_nonfinite=True)
            optimizer.step()
            stats['grad_norm'] = float(norm)
            records.append(dict(stats))
            write_log('optimizer_step', update=update, epoch=epoch, **stats)
        if stop:
            break
    optimizer.zero_grad(set_to_none=True)
    delta = sum(float((p.detach().cpu() - trainable[name]).square().sum())
                for name, p in model.named_parameters() if name in trainable) ** 0.5
    model.eval()
    return dict(optimizer_steps=len(records), adapter_delta_l2=delta,
                kl_early_stop=stop,
                means={key: sum(record[key] for record in records) / len(records)
                       for key in records[0]} if records else {})


class Episode:
    def __init__(self, game_path):
        runner.global_vars.reset_global_vars()
        self.game = runner.Graph(str(game_path), use_index=True)
        self.tracker = RewardTracker(self.game)
        self.history = []
        self.turn = 0
        self.counts = Counter()
        self.total_reward = 0.0

    def inputs(self, tokenizer, args):
        observation = self.game.describe()
        messages, prompt, inputs, dropped = runner.prepare_inputs(
            tokenizer, observation, self.history, args.memory, args.context_limit, args.max_new_tokens)
        return observation, messages, prompt, inputs, dropped

    def summary(self):
        return dict(turns=self.turn, outcomes=dict(self.counts), reward=self.total_reward,
                    key_steps=runner.global_vars.count.key_steps,
                    tools_collected=runner.global_vars.count.tool_collected,
                    actual_escape=actual_escape(self.game))


def collect_turn(model, value_head, tokenizer, generation, episode, args,
                 write_log, phase, seed, update=None, training=False):
    observation, messages, prompt, inputs, dropped = episode.inputs(tokenizer, args)
    prompt_tokens = inputs['input_ids'].shape[1]
    tick = time.monotonic()
    model.eval()
    with torch.no_grad():
        output = model.generate(**inputs.to('cuda'), generation_config=generation)
        response = output[0, prompt_tokens:].tolist()
        eos = generation.eos_token_id
        eos_ids = set(eos if isinstance(eos, list) else [eos])
        stopped = bool(response) and response[-1] in eos_ids
        truncated = len(response) >= args.max_new_tokens and not stopped
        text = tokenizer.decode(response[:-1] if stopped else response, skip_special_tokens=False)
        sample = None
        if training:
            old, values = policy_stats(model, value_head, output, len(response), args.temperature)
            with model.disable_adapter():
                reference, _ = policy_stats(model, value_head, output, len(response),
                                            args.temperature, with_values=False)
            sample = dict(input_ids=output.detach().cpu(), old_log_probs=old.detach().cpu(),
                          ref_log_probs=reference.detach().cpu(), old_values=values.detach().cpu())
    result = runner.react_to_output(episode.game, text, truncated)
    scored = episode.tracker.score(episode.game, result)
    if result['engine_error']:
        # 잘못된 대상 선택은 모델 오류지만 내부 엔진 예외는 학습 데이터로 삼지 않는다.
        if not result['target_errors']:
            raise RuntimeError(result['feedback'])
    write_log('step', phase=phase, seed=seed, update=update, turn=episode.turn,
              observation=observation, input_messages=messages,
              prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
              input_token_ids=output[0, :prompt_tokens].tolist(), response_token_ids=response,
              input_tokens=prompt_tokens, dropped_history_turns=dropped,
              raw_output=tokenizer.decode(response, skip_special_tokens=False),
              output_without_eos=text, generated_tokens=len(response),
              stopped_on_eos=stopped, generation_truncated=truncated,
              seconds=round(time.monotonic() - tick, 3), **result, **scored)
    episode.history.append(dict(position=result['scene_before'], action=result['action'],
                                parse_error=result['parse_error'], feedback=result['feedback']))
    episode.counts[result['action_outcome']] += 1
    episode.total_reward += scored['reward']
    print(f"{phase} update={update} turn={episode.turn} action={result['action']} "
          f"outcome={result['action_outcome']} reward={scored['reward']:.2f}", flush=True)
    episode.turn += 1
    if training:
        sample.update(reward=scored['reward'], terminal=scored['actual_escape'])
    return sample


def bootstrap_value(model, value_head, tokenizer, episode, args):
    if actual_escape(episode.game):
        return 0.0
    _, _, _, inputs, _ = episode.inputs(tokenizer, args)
    with torch.no_grad():
        output = model(**inputs.to('cuda'), use_cache=False, output_hidden_states=True,
                       logits_to_keep=1, return_dict=True)
        return float(value_head(output.hidden_states[-1][0, -1].float()).squeeze())


def evaluate(model, value_head, tokenizer, generation, args, write_log, game_path, phase):
    summaries = []
    for seed in args.eval_seeds:
        torch.manual_seed(seed)
        episode = Episode(game_path)
        for _ in range(args.eval_turns):
            collect_turn(model, value_head, tokenizer, generation, episode, args,
                         write_log, phase, seed)
            if actual_escape(episode.game):
                break
        summary = dict(phase=phase, seed=seed, **episode.summary())
        summaries.append(summary)
        write_log('evaluation', **summary)
    return summaries


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--updates', type=int, default=4)
    parser.add_argument('--rollout_turns', type=int, default=16)
    parser.add_argument('--eval_turns', type=int, default=30)
    parser.add_argument('--eval_seeds', type=int, nargs='+', default=[101, 202])
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--max_new_tokens', type=int, default=2048)
    parser.add_argument('--context_limit', type=int, default=8192)
    parser.add_argument('--memory', type=int, default=10)
    parser.add_argument('--temperature', type=float, default=0.6)
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--value_learning_rate', type=float, default=1e-4)
    parser.add_argument('--ppo_epochs', type=int, default=2)
    parser.add_argument('--minibatch_turns', type=int, default=4)
    parser.add_argument('--gamma', type=float, default=0.99)
    parser.add_argument('--gae_lambda', type=float, default=0.95)
    parser.add_argument('--clip', type=float, default=0.2)
    parser.add_argument('--value_clip', type=float, default=0.2)
    parser.add_argument('--value_coef', type=float, default=0.5)
    parser.add_argument('--kl_coef', type=float, default=0.01)
    parser.add_argument('--target_kl', type=float, default=0.02)
    parser.add_argument('--max_grad_norm', type=float, default=1.0)
    parser.add_argument('--lora_rank', type=int, default=8)
    parser.add_argument('--log_dir', type=Path, default=Path('/mnt/nas/jaehyun/RL_Project/logs/ppo'))
    parser.add_argument('--smoke', action='store_true')
    args = parser.parse_args(argv)
    if args.smoke:
        args.updates, args.rollout_turns, args.eval_turns = 1, 2, 2
        args.eval_seeds = [101]
        args.max_new_tokens, args.context_limit = 64, 2048
        args.minibatch_turns = 2
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('PPO GPU execution requires Slurm')
    if any(getattr(args, key) <= 0 for key in
           ['updates', 'rollout_turns', 'eval_turns', 'ppo_epochs', 'minibatch_turns', 'lora_rank']):
        parser.error('Counts must be positive')
    if not 0 < args.max_new_tokens < args.context_limit <= 16384 or args.memory < 0:
        parser.error('Invalid context/token/history budget')
    if not 0 < args.temperature <= 2 or not 0 <= args.gamma <= 1 or not 0 <= args.gae_lambda <= 1:
        parser.error('Invalid temperature or GAE parameters')
    if any(not 0 <= seed < 2**32 for seed in [args.seed, *args.eval_seeds]):
        parser.error('Seeds must be in [0, 2**32)')
    if any(getattr(args, key) <= 0 for key in ['learning_rate', 'value_learning_rate',
            'clip', 'value_clip', 'target_kl', 'max_grad_norm']) or args.kl_coef < 0 or args.value_coef < 0:
        parser.error('Invalid optimizer/loss parameters')
    return args


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('GPU unavailable in this Slurm allocation')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    model_path = snapshot_download(repo_id=runner.MODEL_ID, revision=runner.REVISION,
                                   cache_dir=runner.CACHE_DIR, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    game_path = runner.REPO_DIR / 'data/game1-1-easy.yaml'
    run_id = runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    root = args.log_dir / run_id
    root.mkdir(parents=True, exist_ok=False)
    source_dir = root / 'source'
    source_dir.mkdir()
    source_hashes = {}
    for name in ['train_escape_ppo.py', 'escape_rewards.py', 'ppo_core.py',
                 'play_escape_deepseek.py', 'run_escape_ppo.sh', 'pyproject.toml', 'uv.lock']:
        path = runner.PROJECT_DIR / name
        shutil.copy2(path, source_dir / name)
        source_hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    settings = {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
    manifest = dict(settings=settings, model=runner.MODEL_ID, revision=runner.REVISION,
                    game='game1-1-easy', game_sha256=hashlib.sha256(game_path.read_bytes()).hexdigest(),
                    source_sha256=source_hashes, instruction=runner.USER_INSTRUCTION,
                    torch=torch.__version__, transformers=transformers.__version__, peft=peft.__version__,
                    reward=RewardTracker(Episode(game_path).game).settings(),
                    slurm_job_id=os.environ['SLURM_JOB_ID'], node=socket.gethostname(),
                    gpu=torch.cuda.get_device_name(), run_id=run_id,
                    algorithm='token PPO; gamma/lambda applied only between game turns; no prompt loss',
                    horizon='rollout boundary bootstraps next observation; actual escape is terminal',
                    evaluation='same game, initial state, sampling and seeds before/after; no held-out game')
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('PPO run:', root, flush=True)
    interrupted = False
    def stop_handler(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, stop_handler)
    began = time.monotonic()
    with (root / 'events.jsonl').open('x') as stream:
        def write_log(event, **fields):
            stream.write(json.dumps(dict(event=event, timestamp_kst=runner.now(), **fields),
                                    ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
        write_log('start', **manifest)
        try:
            base = AutoModelForCausalLM.from_pretrained(model_path, dtype=torch.bfloat16,
                        attn_implementation='sdpa', local_files_only=True).to('cuda')
            model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=args.lora_rank,
                        lora_alpha=2 * args.lora_rank, lora_dropout=0.0, bias='none',
                        target_modules=['q_proj', 'k_proj', 'v_proj', 'o_proj']))
            model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
            model.enable_input_require_grads()
            if any(isinstance(module, nn.Dropout) and module.p != 0 for module in model.modules()):
                raise ValueError('PPO rollout/replay requires disabled dropout')
            value_head = nn.Linear(base.config.hidden_size, 1).to('cuda', dtype=torch.float32)
            nn.init.zeros_(value_head.weight)
            nn.init.zeros_(value_head.bias)
            policy_parameters = [p for p in model.parameters() if p.requires_grad]
            optimizer = torch.optim.AdamW([
                {'params': policy_parameters, 'lr': args.learning_rate},
                {'params': value_head.parameters(), 'lr': args.value_learning_rate},
            ], eps=1e-5, weight_decay=0.0)
            eos = base.generation_config.eos_token_id
            if eos is None:
                eos = tokenizer.eos_token_id
            # top-p/top-k를 끄고 생성 분포와 PPO 확률을 일치시킨다.
            generation = GenerationConfig(max_new_tokens=args.max_new_tokens, do_sample=True,
                         temperature=args.temperature, top_p=1.0, top_k=0, num_beams=1,
                         repetition_penalty=1.0, use_cache=True, eos_token_id=eos,
                         pad_token_id=tokenizer.eos_token_id)
            write_log('model_ready', trainable_parameters=sum(p.numel() for p in policy_parameters),
                      generation=generation.to_dict())
            before = evaluate(model, value_head, tokenizer, generation, args, write_log, game_path, 'before')
            torch.manual_seed(args.seed)
            random.seed(args.seed)
            episode = Episode(game_path)
            updates = []
            for update in range(args.updates):
                samples = []
                for _ in range(args.rollout_turns):
                    if actual_escape(episode.game):
                        write_log('training_episode_end', **episode.summary())
                        episode = Episode(game_path)
                    samples.append(collect_turn(model, value_head, tokenizer, generation, episode,
                                   args, write_log, 'train', args.seed, update, training=True))
                bootstrap = bootstrap_value(model, value_head, tokenizer, episode, args)
                std = prepare_advantages(samples, bootstrap, args)
                stats = update_policy(model, value_head, optimizer, samples, args, write_log, update)
                stats.update(update=update, advantage_std=std, bootstrap=bootstrap,
                             task_reward=sum(sample['reward'] for sample in samples),
                             sampled_reference_kl=float(torch.cat([
                                sample['old_log_probs'] - sample['ref_log_probs'] for sample in samples]).mean()))
                updates.append(stats)
                write_log('update', **stats)
                checkpoint = root / f'checkpoint_{update + 1:03d}'
                model.save_pretrained(checkpoint, safe_serialization=True)
                torch.save(dict(value_head=value_head.state_dict(), optimizer=optimizer.state_dict(),
                                update=update, torch_rng=torch.get_rng_state(),
                                cuda_rng=torch.cuda.get_rng_state_all(), random_rng=random.getstate()),
                           checkpoint / 'training_state.pt')
                # 온라인 표본·이전 확률·가치·GAE를 남겨 업데이트를 감사할 수 있게 한다.
                torch.save(samples, root / f'rollout_{update + 1:03d}.pt')
                write_log('checkpoint', update=update, path=str(checkpoint))
                print('Update:', json.dumps(stats), flush=True)
                del samples
            write_log('training_episode_end', **episode.summary())
            after = evaluate(model, value_head, tokenizer, generation, args, write_log, game_path, 'after')
            summary = dict(before=before, after=after, updates=updates,
                           peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                           elapsed_seconds=time.monotonic() - began,
                           note='Small feasibility pilot; paired seeds on the training game do not establish generalization.')
            (root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            write_log('end', reason='completed', **summary)
        except KeyboardInterrupt:
            interrupted = True
            write_log('end', reason='interrupted', elapsed_seconds=time.monotonic() - began)
        except Exception as error:
            write_log('error', error_type=type(error).__name__, message=str(error))
            raise
    if interrupted:
        raise SystemExit(130)


if __name__ == '__main__':
    main()
