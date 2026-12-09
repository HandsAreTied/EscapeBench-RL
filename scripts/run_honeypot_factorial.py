#!/usr/bin/env python3
"""한 GPU에서 동일 선택 직전 상태의 경고×추론 4조건을 50분 예산으로 평가한다."""
import argparse
from contextlib import redirect_stdout
import copy
import fcntl
import hashlib
import io
import json
import os
from pathlib import Path
import signal
import sys
import time
import uuid

import torch
from transformers import StoppingCriteria, StoppingCriteriaList

import run_escape_honeypot_warning as warning

entry = warning.entry
storage, ppo, env = entry.storage, entry.ppo, warning.environment
SCHEMA = 'honeypot_factorial_local_v1'
SOURCE_RUN = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/honeypot/baseline_01')
SOURCE_EPISODE = 2
CONDITIONS = [dict(condition='A', warning='off', reasoning='off'),
              dict(condition='B', warning='on', reasoning='off'),
              dict(condition='C', warning='off', reasoning='on'),
              dict(condition='D', warning='on', reasoning='on')]


class BudgetReached(Exception):
    pass


class Deadline(StoppingCriteria):
    def __init__(self, end, stopped):
        self.end, self.stopped, self.hit = end, stopped, False

    def __call__(self, input_ids, scores, **kwargs):
        self.hit = bool(self.stopped) or time.monotonic() >= self.end
        return torch.full((input_ids.shape[0],), self.hit, dtype=torch.bool, device=input_ids.device)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir', type=Path, required=True)
    group = p.add_mutually_exclusive_group()
    group.add_argument('--prepare', action='store_true', help='CPU에서 상태/조건을 고정하고 입력을 검증')
    group.add_argument('--resume', action='store_true')
    p.add_argument('--seeds', nargs='+', type=int, default=None)
    p.add_argument('--tail_turns', type=int, default=None)
    a = p.parse_args(argv)
    if not a.prepare and (a.seeds is not None or a.tail_turns is not None):
        p.error('조건은 --prepare 때만 지정합니다')
    if a.prepare:
        a.seeds = a.seeds or [707, 808, 909]
        a.tail_turns = 8 if a.tail_turns is None else a.tail_turns
        if not 1 <= a.tail_turns <= 8 or not 1 <= len(a.seeds) <= 3:
            p.error('1시간 범위의 진단은 최대3seed/조건별8턴입니다')
        if len(set(a.seeds)) != len(a.seeds) or any(not 0 <= x < 2**32 for x in a.seeds):
            p.error('seed 범위/중복을 확인하세요')
    elif not os.environ.get('SLURM_JOB_ID'):
        p.error('GPU 실행은 Slurm 안에서만 가능합니다. CPU 준비는 --prepare')
    return a


def trials_for(seeds):
    trials = []
    for i, seed in enumerate(seeds):
        order = CONDITIONS[i % 4:] + CONDITIONS[:i % 4]
        trials.extend(dict(c, seed=seed, trial_id=f'{seed}_{c["condition"]}') for c in order)
    return trials


def source_hashes():
    result = warning.source_hashes()
    for rel in ('scripts/run_honeypot_factorial.py', 'scripts/run_honeypot_factorial_dev.sh'):
        result[rel] = storage.sha256(warning.ROOT / rel)
    return result


def build_fixture(tokenizer):
    """사전 선정한 기존606궤적을 첫 MANUAL까지 재생한다. 이후 행동은 읽어도 입력하지 않는다."""
    manifest = json.loads((SOURCE_RUN / 'manifest.json').read_text())
    warning.BASE_VERIFY(SOURCE_RUN, manifest)
    saved = storage.load_atomic(SOURCE_RUN / 'checkpoints')
    if saved['identity'] != storage.sha256(SOURCE_RUN / 'manifest.json'):
        raise ValueError('기준선 manifest 불일치')
    rows = {}; sources = []
    for attempt, limit in saved['state']['commits'].items():
        path = SOURCE_RUN / f'events_{attempt}.jsonl'
        sources.append(dict(file=path.name, sha256=storage.sha256(path), committed_seq=limit))
        with path.open() as stream:
            for line in stream:
                x = json.loads(line)
                if x['seq'] <= limit and x['event'] == 'step' and x['episode_id'] == SOURCE_EPISODE:
                    if x['turn'] in rows:
                        raise ValueError('기준선 턴 중복')
                    rows[x['turn']] = x
    settings = argparse.Namespace(**manifest['settings'])
    with redirect_stdout(io.StringIO()):
        episode = env.HoneypotEpisode(entry.GAME, settings, SOURCE_EPISODE)
        for turn in range(len(rows)):
            row = rows[turn]
            selected = episode.select(settings); episode.inputs(tokenizer, selected)
            if episode.current_hint():
                episode.hint_turns_seen += 1
                if episode.fresh_hint(): episode.hint_count += 1
            if selected.thinking != row['thinking']:
                raise ValueError('재생 추론 모드 불일치')
            result = ppo.finish_action(episode, tokenizer, row['output_without_eos'], selected,
                                      row['generation_truncated'])
            for k in ('action', 'feedback', 'actual_escape', 'key_steps'):
                if result[k] != row[k]:
                    raise ValueError(f'기준선 재생 불일치: {turn}/{k}')
            if result['terminal_event'] == 'manual':
                break
        else:
            raise ValueError('기준선에 MANUAL이 없습니다')
    assert episode.game.terminal_state == 'preview' and not episode.game.bypass_used
    assert not env.actual_escape(episode.game)
    return storage.snapshot_episode(episode), manifest, dict(source_run=str(SOURCE_RUN),
        source_episode=SOURCE_EPISODE, source_sampling_seed=manifest['settings']['eval_seeds'][SOURCE_EPISODE],
        last_replayed_turn=episode.turn - 1, source_manifest_sha256=storage.sha256(SOURCE_RUN / 'manifest.json'),
        event_sources=sources, kind='replayed_local_decision_state_not_new_full_game')


def branch_episode(fixture, trial):
    episode = storage.restore_episode(copy.deepcopy(fixture))
    # 개입은 첫 미리보기부터다. 직전 MANUAL 피드백과 현재 관찰의 경고 조건을 맞춘다.
    last = episode.history[-1]
    if episode.game.terminal_state != 'preview' or last['feedback'].count(warning.BASE_PREVIEW) != 1:
        raise ValueError('첫 MANUAL 직후 상태가 아닙니다')
    last['feedback'] = last['feedback'].replace(warning.BASE_PREVIEW, warning.preview(trial['warning']))
    if getattr(episode, 'terminal_decision_consumed', False):
        raise ValueError('이미 단말 추론 개입을 소비한 상태입니다')
    return episode


def trial_cli(trial):
    return argparse.Namespace(terminal_warning=trial['warning'], terminal_reasoning=trial['reasoning'])


def write_json(path, value):
    temp = path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(value, f, ensure_ascii=False, indent=2, allow_nan=False); f.write('\n')
        f.flush(); os.fsync(f.fileno())
    os.replace(temp, path)


def prepare(args):
    root = args.run_dir.resolve(); root.mkdir(parents=True, exist_ok=False)
    tokenizer = entry.AutoTokenizer.from_pretrained(entry.probe.goal.verified_snapshot(), local_files_only=True)
    fixture, parent, provenance = build_fixture(tokenizer)
    torch.save(dict(snapshot=fixture), root / 'fixture.pt')
    trials = trials_for(args.seeds)
    inputs = []
    for c in CONDITIONS:
        with warning.runtime(trial_cli(c)):
            episode = branch_episode(fixture, c)
            settings = argparse.Namespace(**parent['settings'])
            chosen = episode.select(settings)
            obs, messages, prompt, tokens, dropped = episode.inputs(tokenizer, chosen)
            if chosen.thinking != (c['reasoning'] == 'on'):
                raise ValueError('첫 판단 추론 조건 불일치')
            if (warning.WARNING in obs) != (c['warning'] == 'on'):
                raise ValueError('첫 판단 경고 조건 불일치')
            inputs.append(dict(c, input_tokens=tokens['input_ids'].shape[1],
                max_new_tokens=chosen.max_new_tokens, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                input_messages=messages, dropped_history_turns=dropped))
    manifest = dict(schema=SCHEMA, settings=parent['settings'], policy_origin=parent['policy_origin'],
        policy='frozen_checkpoint_032', packages=entry.probe.runner.package_versions(),
        model=entry.probe.goal.MODEL_ID, revision=entry.probe.goal.REVISION,
        source_sha256=source_hashes(), source=provenance, fixture_sha256=storage.sha256(root / 'fixture.pt'),
        warning_text=warning.WARNING, trials=trials, tail_turns=args.tail_turns,
        wall_budget_seconds=3000, scope='local_8_turn_max_not_full_escape_evaluation',
        created_kst=entry.probe.runner.now())
    write_json(root / 'manifest.json', manifest)
    write_json(root / 'cpu_inputs.json', dict(gpu_used=False, weights_loaded=False, inputs=inputs))
    import shutil
    for rel in manifest['source_sha256']:
        dest = root / 'source' / rel; dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(warning.ROOT / rel, dest)
    print(json.dumps(dict(prepared=str(root), trials=len(trials), max_generated_actions=len(trials)*args.tail_turns,
                         initial_game_turn=provenance['last_replayed_turn']+1, gpu_used=False), ensure_ascii=False))


def timed_turn(model, tokenizer, generation, episode, settings, deadline, stopped):
    chosen = episode.select(settings)
    config = copy.deepcopy(generation); config.max_new_tokens = chosen.max_new_tokens
    observation, messages, prompt, inputs, dropped = episode.inputs(tokenizer, chosen)
    hint = copy.deepcopy(episode.current_hint())
    if hint:
        episode.hint_turns_seen += 1
        if episode.fresh_hint(): episode.hint_count += 1
    device = next(model.parameters()).device
    guard = Deadline(deadline, stopped); started = time.monotonic()
    if stopped or started >= deadline: raise BudgetReached()
    with torch.inference_mode():
        output = model.generate(**inputs.to(device), generation_config=config,
                                stopping_criteria=StoppingCriteriaList([guard]))
    if guard.hit or stopped or time.monotonic() >= deadline:
        raise BudgetReached()
    length = inputs['input_ids'].shape[1]
    decoded = entry.probe.runner.decode_response(tokenizer, output[0, length:].tolist(), config)
    turn = episode.turn
    result = ppo.finish_action(episode, tokenizer, decoded['output_without_eos'], chosen,
                              decoded['generation_truncated'])
    return dict(turn=turn, hint=hint, observation=observation, input_messages=messages,
        input_token_ids=output[0, :length].tolist(), response_token_ids=output[0, length:].tolist(),
        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), dropped_history_turns=dropped,
        generated_tokens=output.shape[1]-length, seconds=time.monotonic()-started, **decoded, **result)


def branch_result(trial, steps, episode):
    first = steps[0]
    return dict(trial, steps=len(steps), first_action=first['action'], first_parse_error=first['parse_error'],
        first_thinking=first['thinking'], first_override=first['terminal_reasoning_override'],
        bypass_within_window=episode.game.bypass_used, actual_escape=env.actual_escape(episode.game),
        ending=env.ending(episode.game) or 'continuation_cap',
        parse_errors=sum(bool(x['parse_error']) for x in steps),
        on_turns=sum(x['thinking'] for x in steps),
        generated_tokens=sum(x['generated_tokens'] for x in steps))


def run(args):
    began = time.monotonic(); root = args.run_dir.resolve()
    m = json.loads((root / 'manifest.json').read_text())
    if m['schema'] != SCHEMA or m['source_sha256'] != source_hashes():
        raise ValueError('실행 소스/스키마가 준비한 조건과 다릅니다')
    if m['packages'] != entry.probe.runner.package_versions() or m['fixture_sha256'] != storage.sha256(root/'fixture.pt'):
        raise ValueError('패키지/초기상태 해시 불일치')
    warning.BASE_VERIFY(SOURCE_RUN, json.loads((SOURCE_RUN/'manifest.json').read_text()))
    if storage.sha256(SOURCE_RUN/'manifest.json') != m['source']['source_manifest_sha256']:
        raise ValueError('상태 원본 manifest 변경')
    if m['trials'] != trials_for(list(dict.fromkeys(t['seed'] for t in m['trials']))) or not 1 <= m['tail_turns'] <= 8:
        raise ValueError('실험 조건 순서/길이가 잘못됐습니다')
    fixture = torch.load(root/'fixture.pt', map_location='cpu', weights_only=True)['snapshot']
    identity = storage.sha256(root/'manifest.json'); deadline = began + min(m['wall_budget_seconds'], 3000)
    stopped = []
    state = dict(index=0, steps=[], results=[], episode=None, seq=0, commits={})
    episode = None; status = 'running'
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        handlers = {sig: signal.signal(sig, lambda signum, frame: stopped.append(signum))
                    for sig in (signal.SIGUSR1, signal.SIGTERM, signal.SIGINT)}
        try:
            if args.resume:
                payload = storage.load_atomic(root/'checkpoints')
                if payload['identity'] != identity: raise ValueError('재개 manifest 불일치')
                state = payload['state']
            elif (root/'checkpoints/latest.json').exists():
                raise ValueError('기존 실행은 --resume을 사용하세요')
            if not torch.cuda.is_available(): raise RuntimeError('Slurm GPU가 없습니다')
            tokenizer = entry.AutoTokenizer.from_pretrained(entry.probe.goal.verified_snapshot(), local_files_only=True)
            base, audit = entry.probe.runner.load_text_model(entry.probe.goal.verified_snapshot())
            model, _ = entry.probe.followup.trainer.attach_lora(base, 8)
            entry.probe.followup.restore_adapter(model, entry.probe.mixed.DEFAULT_POLICY)
            model.requires_grad_(False); model.eval()
            policy_hash = ppo.tensor_digest(ppo.adapter_state(model))
            if args.resume:
                if payload['policy_sha256'] != policy_hash: raise ValueError('동결 정책 변경')
                episode = storage.restore_episode(state['episode']) if state['episode'] else None
                storage.restore_rng(payload['rng'])
            generation = entry.probe.runner.make_generation_config(tokenizer, base, dict(max_new_tokens=4192,
                do_sample=True, temperature=m['settings']['temperature'], top_p=1., top_k=0, num_beams=1,
                repetition_penalty=1., use_cache=True))
            attempt = uuid.uuid4().hex[:8]
            with (root/f'events_{attempt}.jsonl').open('x') as events:
                def log(event, **fields):
                    state['seq'] += 1
                    events.write(json.dumps(dict(event=event, seq=state['seq'], attempt=attempt,
                        timestamp_kst=entry.probe.runner.now(), **fields), ensure_ascii=False, allow_nan=False)+'\n')
                    events.flush()

                def save():
                    state['commits'][attempt] = state['seq']
                    state['episode'] = storage.snapshot_episode(episode) if episode else None
                    storage.save_atomic(root/'checkpoints', dict(identity=identity, policy_sha256=policy_hash,
                        state=state, rng=storage.rng_state()))
                    write_json(root/'summary.json', dict(status=status, scope=m['scope'], planned=len(m['trials']),
                        completed=len(state['results']), results=state['results'],
                        current_trial=state['index'], current_trial_steps=len(state['steps']),
                        elapsed_seconds=time.monotonic()-began, gpu_used=True, ppo_updates=0))

                log('attempt_start', gpu=torch.cuda.get_device_name(), policy_sha256=policy_hash,
                    job_id=os.environ.get('SLURM_JOB_ID'), loading_info=audit)
                save()
                try:
                    while state['index'] < len(m['trials']):
                        if stopped or time.monotonic() >= deadline: raise BudgetReached()
                        trial = m['trials'][state['index']]
                        with warning.runtime(trial_cli(trial)):
                            if episode is None:
                                episode = branch_episode(fixture, trial); entry.seed_episode(trial['seed'])
                                log('trial_start', **trial); save()
                            before, rng = storage.snapshot_episode(episode), storage.rng_state()
                            try:
                                row = timed_turn(model, tokenizer, generation, episode,
                                    argparse.Namespace(**m['settings']), deadline, stopped)
                            except BudgetReached:
                                episode = storage.restore_episode(before); storage.restore_rng(rng)
                                raise
                            trial_fields = {('reasoning_condition' if k == 'reasoning' else k): v for k, v in trial.items()}
                            log('step', **trial_fields, branch_turn=len(state['steps']), **row)
                            state['steps'].append({k: row[k] for k in ('action', 'parse_error', 'thinking',
                                'terminal_reasoning_override', 'generated_tokens')})
                            if env.ending(episode.game) or len(state['steps']) >= m['tail_turns']:
                                result = branch_result(trial, state['steps'], episode)
                                state['results'].append(result); log('trial_end', **result)
                                state['index'] += 1; state['steps'] = []; episode = None
                            save()
                        print(f"completed={len(state['results'])}/{len(m['trials'])} elapsed={time.monotonic()-began:.1f}s", flush=True)
                    status = 'completed'
                except BudgetReached:
                    status = 'interrupted' if stopped else 'budget_exhausted'
                    log('budget_stop', signals=stopped, incomplete=True)
                except Exception as error:
                    # 미완료 행동은 커밋하지 않고 직전 안전 저장을 남긴다.
                    log('error', error_type=type(error).__name__, message=str(error))
                    write_json(root/'error.json', dict(type=type(error).__name__, message=str(error)))
                    raise
                if ppo.tensor_digest(ppo.adapter_state(model)) != policy_hash:
                    raise ValueError('평가 중 정책이 변경됐습니다')
                save()
                print(json.dumps(dict(status=status, completed=len(state['results']), planned=len(m['trials']),
                    elapsed_seconds=time.monotonic()-began, run_dir=str(root)), ensure_ascii=False))
        finally:
            for sig, handler in handlers.items(): signal.signal(sig, handler)


def main(argv=None):
    args = parse_args(argv); torch.set_num_threads(2)
    prepare(args) if args.prepare else run(args)


if __name__ == '__main__':
    main()
