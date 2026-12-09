"""잠재함수·행동 비용 PPO. 단일 GPU 또는 두 GPU 분할을 지원한다."""
import argparse
from collections import Counter
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
from functools import partial
import json
import os
from pathlib import Path
import random
import signal
import time
import uuid

import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

import train_escape_ppo_qwen35_9b_multienv as original
from escape_potential_reward import PotentialBranch, PotentialRewardConfig
from ppo_core import sampled_log_probs

ppo = original.ppo
entry, base, batch = original.entry, original.base, original.batch
PROTOCOL = 'multienv_potential_ppo_v1'


def parse_args(argv=None):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--compute_dtype', choices=['bfloat16', 'float32'], default='float32')
    parser.add_argument('--max_batch_size', type=int, default=1)
    parser.add_argument('--potential_scale', type=float, default=5.)
    parser.add_argument('--step_cost', type=float, default=.001)
    parser.add_argument('--repeat_cost', type=float, default=.001)
    parser.add_argument('--diagnostic', action='store_true')
    parser.add_argument('--single_trajectory', action='store_true')
    parser.add_argument('--game', choices=list(ppo.TRAIN_GAMES), default=ppo.TRAIN_GAMES[0])
    extra, rest = parser.parse_known_args(argv)
    defaults = ['--gamma', '.9998', '--rounds', '4', '--updates', '1',
                '--train_seeds', '2701', '--soft_minutes', '40', '--hard_minutes', '45',
                '--log_dir', str(base.goal.LOG_ROOT / 'ppo_potential_diagnostic')]
    args = original.parse_args(defaults + rest)
    if args.resume:
        parser.error('이번 진단은 원본에서 시작합니다. 기존 보상 checkpoint를 재개하지 않습니다')
    if extra.max_batch_size < 1:
        parser.error('max_batch_size는 양수여야 합니다')
    vars(args).update(vars(extra))
    if args.single_trajectory and (len(args.train_seeds) != 1 or
                                   args.updates * args.rounds != args.episode_turns):
        parser.error('단일 시행은 seed 하나와 updates*rounds=episode_turns가 필요합니다')
    reward_config(args)
    return args


def reward_config(args):
    return PotentialRewardConfig(gamma=args.gamma, potential_scale=args.potential_scale,
                                 step_cost=args.step_cost, repeat_cost=args.repeat_cost)


def policy_stats(model, head, ids, response_length, temperature=.7, with_value=True):
    """전체 어휘×긴 응답 logits를 보관하지 않고 같은 확률/gradient를 계산한다."""
    raw = model.get_base_model()
    hidden = raw.model(input_ids=ids, attention_mask=torch.ones_like(ids),
                       use_cache=False, return_dict=True).last_hidden_state
    predicted = hidden[0, -response_length-1:-1]
    targets = ids[0, -response_length:]

    def chunk_logp(states, tokens):
        logits = raw.lm_head(states)
        return sampled_log_probs(logits, tokens.to(logits.device), temperature)

    parts = []
    for start in range(0, response_length, 64):
        h, t = predicted[start:start+64], targets[start:start+64]
        part = (checkpoint(chunk_logp, h, t, use_reentrant=False)
                if torch.is_grad_enabled() else chunk_logp(h, t))
        parts.append(part)
    logp = torch.cat(parts)
    value = (head(hidden[0, -response_length-1].to(head.weight.device).float()).squeeze()
             if with_value else None)
    return logp, value


def input_value(model, head, ids):
    with torch.no_grad():
        x = torch.tensor([ids], device=model.get_input_embeddings().weight.device)
        out = model.get_base_model().model(input_ids=x, attention_mask=torch.ones_like(x),
                                          use_cache=False, return_dict=True)
        return float(head(out.last_hidden_state[0, -1].to(head.weight.device).float()).squeeze())


@contextmanager
def isolated_protocol(args):
    """이 프로세스 안에서만 기존 수집/GAE/업데이트를 새 분기로 연결한다."""
    old = (entry.ScenarioBranch, entry.BatchSizing, ppo.policy_stats, ppo.input_value,
           ppo.PROTOCOL, ppo.validate_games)
    entry.ScenarioBranch = partial(PotentialBranch, reward_config=reward_config(args))
    entry.BatchSizing = lambda maximum: old[1](maximum=min(maximum, args.max_batch_size))
    ppo.policy_stats, ppo.input_value = policy_stats, input_value
    ppo.PROTOCOL = 'single_trajectory_potential_ppo_v1' if args.single_trajectory else PROTOCOL
    if args.single_trajectory:
        def validate_single(games):
            if list(games) != [args.game]:
                raise ValueError('단일 시행 checkpoint의 환경이 다릅니다')
        ppo.validate_games = validate_single
    try:
        yield
    finally:
        (entry.ScenarioBranch, entry.BatchSizing, ppo.policy_stats,
         ppo.input_value, ppo.PROTOCOL, ppo.validate_games) = old


def load_model(dtype):
    snapshot = base.goal.verified_snapshot()
    config = base.runner.Qwen3_5Config.from_pretrained(snapshot, local_files_only=True).text_config
    if torch.cuda.device_count() == 2:
        # 큰 embedding/head는 0번에 두고 decoder 층을 분할한다. CPU offload는 사용하지 않는다.
        mapping = {'model.embed_tokens': 0, 'model.rotary_emb': 0, 'model.norm': 0, 'lm_head': 0}
        mapping.update({f'model.layers.{i}': 0 if i < 12 else 1
                        for i in range(config.num_hidden_layers)})
    else:
        mapping = {'': 0}
    model, info = base.runner.Qwen3_5ForCausalLM.from_pretrained(
        snapshot, config=config, dtype=getattr(torch, dtype), device_map=mapping,
        attn_implementation='sdpa', local_files_only=True, output_loading_info=True)
    audit = {k: [str(v) for v in info.get(k, [])]
             for k in ('missing_keys', 'unexpected_keys', 'mismatched_keys', 'error_msgs')}
    if any(audit.values()):
        raise RuntimeError('가중치 로딩 불일치: ' + json.dumps(audit))
    return model.eval(), mapping


def memory_all():
    return [dict(device=i, name=torch.cuda.get_device_name(i),
                 allocated=torch.cuda.memory_allocated(i),
                 peak_allocated=torch.cuda.max_memory_allocated(i),
                 reserved=torch.cuda.memory_reserved(i),
                 total=torch.cuda.get_device_properties(i).total_memory)
            for i in range(torch.cuda.device_count())]


def archive(root):
    hashes = {}
    for game in ppo.TRAIN_GAMES:
        hashes.update(base.archive(root, game))
    for name in ('tests/test_escape_potential_reward.py',
                 'scripts/verify_escape_ppo_potential_a5000.sh',
                 'scripts/run_escape_ppo_potential_single.sh',
                 'scripts/run_escape_ppo_potential_multienv.sh'):
        path = base.WORKSPACE / name
        dest = root / 'source' / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        entry.shutil.copy2(path, dest)
        hashes[name] = ppo.state_io.sha(path)
    return hashes


def train_single(model, head, optimizer, tokenizer, generation, branches, cfg,
                 args, root, manifest, runtime, log, began):
    """게임을 초기화하지 않고 한 시행에서 수집→업데이트를 반복한다."""
    if len(branches) != 1:
        raise ValueError('단일 시행만 허용합니다')
    branch = branches[0]
    deadline, soft = began+args.hard_minutes*60, began+args.soft_minutes*60
    reason, safe, latest = 'error', True, None
    saved_at, saved_turns = time.monotonic(), runtime['total_turns']

    def save():
        nonlocal latest, saved_at, saved_turns
        runtime['fingerprints'] = original.fingerprints(branches, tokenizer, cfg)
        latest = ppo.save_training(root, model, head, optimizer, branches, manifest, runtime)
        saved_at, saved_turns = time.monotonic(), runtime['total_turns']
        log('checkpoint', path=str(latest), update=runtime['update'],
            phase=runtime['phase'], collected=len(runtime['samples']))

    save()
    try:
        while runtime['total_turns'] < cfg.eval_turns and not branch.finished(cfg.eval_turns):
            while len(runtime['samples']) < args.rounds and not branch.finished(cfg.eval_turns):
                if time.monotonic() >= soft:
                    raise TimeoutError('단일 시행 수집 시간 제한')
                prepared = branch.prepare(tokenizer, cfg)
                safe = False
                tick = time.monotonic()
                samples = original.consume_batch(model, head, tokenizer, generation, [prepared],
                            cfg, runtime['update'], deadline, log)
                if samples is None:
                    safe = True  # try_generate는 OOM 시 RNG를 복원하고 commit하지 않는다.
                    raise RuntimeError('단일 행동도 GPU 메모리에 들어가지 않습니다')
                runtime['samples'].extend(samples)
                runtime['total_turns'] += len(samples)
                safe = True
                log('collection_batch', update=runtime['update'], size=1,
                    thinking=prepared['selected'].thinking, seconds=time.monotonic()-tick,
                    collected=len(runtime['samples']), total_turns=runtime['total_turns'])
                print(f"collect turn={runtime['total_turns']}/{cfg.eval_turns} "
                      f"update={runtime['update']} pending={len(runtime['samples'])}/{args.rounds}", flush=True)
                if runtime['total_turns']-saved_turns >= 64 or time.monotonic()-saved_at >= 300:
                    save()
            if not runtime['samples']:
                break
            last = runtime['samples'][-1]
            bootstrap = (0. if last['terminal'] else last['timeout_value'] if last['truncated']
                         else ppo.input_value(model, head, branch.prepare(tokenizer, cfg)['ids']))
            stats = ppo.advantages(runtime['samples'], {branch.id: bootstrap}, args)
            runtime['phase'] = 'ready'
            save()
            if time.monotonic() >= soft:
                raise TimeoutError('단일 시행 업데이트 전 시간 제한')
            safe = False
            updated = ppo.update_policy(model, head, optimizer, runtime['samples'], args,
                                         log, runtime['update'], deadline=deadline)
            safe = True
            samples = runtime['samples']
            components = Counter()
            for sample in samples:
                components.update(sample['reward_components'])
            log('update', update=runtime['update'], **stats, **updated,
                samples_by_game=dict(Counter(s['game'] for s in samples)),
                task_reward=sum(s['reward'] for s in samples), reward_components=dict(components),
                on_turns=sum(s['thinking'] for s in samples),
                on_tokens=sum(len(s['old_log_probs']) for s in samples if s['thinking']),
                off_tokens=sum(len(s['old_log_probs']) for s in samples if not s['thinking']),
                reference_kl=sum(s['reference_kl'] for s in samples)/len(samples),
                total_turns=runtime['total_turns'])
            torch.save(samples, root/f"rollout_{runtime['update']:04d}.pt")
            runtime['update'] += 1
            runtime['samples'] = []
            runtime['phase'] = 'collect'
            save()
            print('update completed', runtime['update'], updated, flush=True)
        reason = 'escaped' if branch.steps[-1]['actual_escape'] else 'completed'
        log('training_episode_end', episode_id=branch.episode.episode_id,
            **branch.result(cfg.eval_turns, 'completed'))
    except (TimeoutError, batch.GenerationDeadline):
        reason = 'time_limit'
    except KeyboardInterrupt:
        reason = 'interrupted'
    except Exception as error:
        log('error', error_type=type(error).__name__, message=str(error))
        raise
    finally:
        if safe and reason != 'error':
            save()
        report = dict(reason=reason, completed_updates=runtime['update'],
            total_train_turns=runtime['total_turns'], pending_samples=len(runtime['samples']),
            latest_checkpoint=str(latest), safe_boundary=safe,
            elapsed_seconds=time.monotonic()-began, train_games=[branch.game_name],
            test_game_used=False, single_trajectory=True, environment_resets=0,
            actual_escape=bool(branch.steps and branch.steps[-1]['actual_escape']))
        (root/'summary.json').write_text(json.dumps(report, indent=2))
        log('end', **report)
    return report


def main(argv=None):
    args = parse_args(argv)
    if not args.check and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        raise ValueError('GPU 진단은 Slurm에서만 실행합니다')
    began = time.monotonic()
    torch.set_num_threads(2 if args.check else 4)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    baseline = json.loads((original.BASELINE / 'manifest.json').read_text())
    ppo.state_io.verify_sources(baseline)
    root = args.log_dir / (base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')
                           + '_' + uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    print('Potential PPO:', root, flush=True)
    cfg = base.settings(args.episode_turns, 0)
    tokenizer = base.AutoTokenizer.from_pretrained(base.goal.verified_snapshot(), local_files_only=True)
    with isolated_protocol(args):
        games = (args.game,) if args.single_trajectory else ppo.TRAIN_GAMES
        with open(os.devnull, 'w') as sink, redirect_stdout(sink):
            branches = entry.make_branches(games, args.train_seeds, cfg)
        manifest = dict(training_protocol=ppo.PROTOCOL, model=base.goal.MODEL_ID,
            revision=base.goal.REVISION, training_updates=0, adapter_loaded=True,
            train_games=list(games), test_game='game3-2-easy',
            policy_origin='fresh_lora_on_original_9b; no032',
            settings={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            agent_settings=vars(cfg), reward_config=asdict(reward_config(args)),
            reward_protocol='escape_potential_step_repeat_v1',
            instruction_by_mode=baseline['instruction_by_mode'],
            baseline_run=str(original.BASELINE), compute_dtype=args.compute_dtype,
            comparison_limit='single online training trajectory; not frozen evaluation' if args.single_trajectory
                             else 'online training on Train1-1/2-1; evaluate frozen final policy separately against baseline',
            source_sha256=archive(root), packages=base.runner.package_versions(),
            slurm_job_id=os.environ.get('SLURM_JOB_ID'),
            loss='environment_turn_GAE; token_mean_per_action; equal_action_minibatch_mean')
        (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
        if args.check:
            modes = {str(on): [dict(game=p['branch'].game_name, tokens=len(p['ids']),
                                   thinking=p['selected'].thinking,
                                   max_new_tokens=p['selected'].max_new_tokens)
                               for p in entry.smoke_inputs(branches, tokenizer, cfg, on)]
                     for on in (False, True)}
            (root / 'preflight.json').write_text(json.dumps(dict(passed=True, gpu_used=False, modes=modes), indent=2))
            print('CPU preflight passed', flush=True)
            return
        with (root / 'events.jsonl').open('x') as stream:
            def log(event, **fields):
                stream.write(json.dumps(dict(event=event, timestamp_kst=base.runner.now(), **fields),
                                        ensure_ascii=False, allow_nan=False) + '\n')
                stream.flush()
            log('start', **manifest)
            previous = signal.signal(signal.SIGTERM, lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
            try:
                model, mapping = load_model(args.compute_dtype)
                model, targets = original.lora.attach_lora(model, args.lora_rank)
                head = nn.Linear(model.config.hidden_size, 1).to('cuda:0', dtype=torch.float32)
                nn.init.zeros_(head.weight)
                nn.init.zeros_(head.bias)
                optimizer = torch.optim.AdamW([
                    dict(params=[p for p in model.parameters() if p.requires_grad], lr=args.learning_rate),
                    dict(params=head.parameters(), lr=args.value_learning_rate)], eps=1e-5, weight_decay=0.)
                for b in branches:
                    b.generator = torch.Generator(device='cuda:0').manual_seed(b.generator_seed)
                generation = base.runner.make_generation_config(tokenizer, model, dict(
                    max_new_tokens=4192, do_sample=False, top_p=1., top_k=0,
                    num_beams=1, repetition_penalty=1., use_cache=True))
                model.eval()
                head.eval()
                log('model_ready', device_map=mapping, devices=memory_all(),
                    lora_target_count=len(targets), trainable_parameters=sum(
                        p.numel() for p in model.parameters() if p.requires_grad))
                print('model_ready', memory_all(), flush=True)
                if args.diagnostic or args.smoke:
                    original.diagnostic(model, head, tokenizer, generation, branches, cfg,
                                        began + args.hard_minutes * 60, log, args)
                    log('diagnostic_complete', devices=memory_all())
                    print('ON/OFF and gradient diagnostic passed', flush=True)
                runtime = dict(update=0, total_turns=0, samples=[], phase='collect')
                train = train_single if args.single_trajectory else original.train
                report = train(model, head, optimizer, tokenizer, generation, branches,
                                        cfg, args, root, manifest, runtime, log, began)
                log('gpu_memory_final', devices=memory_all())
                if report['reason'] not in ('completed', 'escaped') or (
                    report['reason'] == 'completed' and report['completed_updates'] != args.updates):
                    raise RuntimeError('계획한 학습이 완료되지 않았습니다: ' + report['reason'])
            except BaseException as error:
                log('diagnostic_error', error_type=type(error).__name__, message=str(error),
                    devices=memory_all())
                raise
            finally:
                signal.signal(signal.SIGTERM, previous)


if __name__ == '__main__':
    main()
