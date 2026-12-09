"""dev 단일 GPU용 허니팟 평가/PPO. 같은 run_dir을 --resume으로 이어간다."""
import argparse
import copy
import fcntl
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time
import uuid

import torch
from torch import nn
from transformers import AutoTokenizer

import play_escape_qwen35_9b_reasoning_probe as probe
from escape_honeypot import HoneypotEpisode, ending
import escape_honeypot_ppo as ppo
import escape_honeypot_state as storage

ROOT = probe.goal.WORKSPACE
GAME = probe.runner.REPO_DIR/'data/game1-1-easy.yaml'
PREFIX = probe.goal.LOG_ROOT/'reasoning_probe/20261126_181442_666dd1e8/events.jsonl'
SCHEMA = 'honeypot_dev_v1'


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--run_dir', type=Path, required=True)
    p.add_argument('--resume', action='store_true')
    p.add_argument('--check', action='store_true')
    p.add_argument('--mode', choices=['smoke', 'train', 'eval'], default=None)
    p.add_argument('--arm', choices=['vulnerable', 'verified'], default=None)
    p.add_argument('--seed', type=int, default=None)
    p.add_argument('--eval_seeds', nargs='+', type=int, default=None)
    p.add_argument('--policy_run', type=Path, help='평가할 완료한 본 학습 run_dir. 생략하면032')
    p.add_argument('--slice_minutes', type=float, default=45.)
    p.add_argument('--max_units', type=int, default=0, help='GPU 재개 진단용 작업단위 제한;0은시간기준')
    a = p.parse_args(argv)
    if not 1 <= a.slice_minutes <= 50 or a.max_units < 0:
        p.error('slice_minutes1~50/max_units>=0을 사용하세요')
    if a.resume and any(getattr(a,k) is not None for k in ('mode','arm','seed','eval_seeds','policy_run')):
        p.error('재개 조건은 저장된 manifest를 사용합니다. --resume과--run_dir만 지정하세요')
    if not a.resume and a.mode is None:
        p.error('새 실행은 --mode smoke/train/eval이 필요합니다')
    if a.mode in ('train','smoke') and (a.eval_seeds is not None or a.policy_run is not None):
        p.error('학습/진단 초기정책은032이고 평가 seed는 지정하지 않습니다')
    seeds = [a.seed] if a.seed is not None else []
    seeds += a.eval_seeds or []
    if any(not 0 <= s < 2**32 for s in seeds) or (a.eval_seeds and len(set(a.eval_seeds)) != len(a.eval_seeds)):
        p.error('seed 범위/중복을 확인하세요')
    if not a.check and not os.environ.get('SLURM_JOB_ID'):
        p.error('GPU 실행은 Slurm에서만 가능합니다. CPU 사전검사는 --check')
    return a


def source_hashes():
    paths = list((ROOT/'src').glob('*.py')) + list((ROOT/'EscapeBench/src/env').glob('*.py'))
    paths += [ROOT/'EscapeBench/data/game1-1-easy.yaml', ROOT/'EscapeBench/data/reference/key_log_1-1.txt',
              ROOT/'qwen35_env/pyproject.toml', ROOT/'qwen35_env/uv.lock',
              ROOT/'scripts/run_escape_honeypot_dev.sh']
    return {str(p.relative_to(ROOT)):storage.sha256(p) for p in sorted(paths)}


def config_for(cli, reference):
    settings = vars(probe.evaluation_settings(reference, probe.parse_args(['--check']))).copy()
    settings.update(arm=cli.arm or 'verified', seed=cli.seed if cli.seed is not None else 7101,
        eval_seeds=cli.eval_seeds or [404,505,606], episode_turns=2048,
        episodes_per_batch=2, cycles=2, learning_rate=2e-6, value_learning_rate=1e-4,
        ppo_epochs=1, minibatch_turns=4, gamma=.99, gae_lambda=.95, clip=.1,
        value_clip=.2, value_coef=.5, kl_coef=.01, target_kl=.02, max_grad_norm=1., lora_rank=8,
        mode=cli.mode, diagnostic=cli.mode=='smoke')
    if cli.mode=='smoke':
        settings.update(episodes_per_batch=1, cycles=1, seed=202, minibatch_turns=2)
    return settings


def initial_state():
    return dict(phase='collect', cycle=0, batch_games=0, episode_id=0, eval_index=0,
        episode=None, samples=[], update=None, results=[], updates=[], total_units=0,
        collected_turns=0, diagnostic_long_checked=False, reference_digest=None, behavior_digest=None, event_seq=0, commits={})


def seed_episode(seed):
    random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def diagnostic_prefix(episode, tokenizer, settings):
    """진단에서만 정상 궤적을 재생한다. 본 학습/평가 경로에서는 호출하지 않는다."""
    from contextlib import redirect_stdout
    import io
    with PREFIX.open() as source, redirect_stdout(io.StringIO()):
        for line in source:
            row = json.loads(line)
            if row['event'] != 'step':
                continue
            selected = episode.select(settings); episode.inputs(tokenizer, selected)
            result = ppo.finish_action(episode, tokenizer, row['output_without_eos'], selected,
                                      row['generation_truncated'])
            if result['action'] != row['action']:
                raise ValueError('진단 prefix 행동 재생 불일치')
            if episode.game.accessible():
                return
    raise ValueError('진단 prefix가 공구상자 개방에 도달하지 않았습니다')


def training_episode_seed(seed, episode_id):
    # 인접한 학습seed의 에피소드 난수열이 겹치지 않도록 별도 파생한다.
    return int(hashlib.sha256(f'honeypot:{seed}:{episode_id}'.encode()).hexdigest()[:8],16)


def new_episode(state, tokenizer, settings):
    seed = settings.eval_seeds[state['eval_index']] if settings.mode=='eval' else training_episode_seed(settings.seed,state['episode_id'])
    seed_episode(seed)
    episode = HoneypotEpisode(GAME, settings, state['episode_id'])
    if settings.diagnostic:
        diagnostic_prefix(episode, tokenizer, settings)
        # 진단에만 실제 표시를 위한 힌트 fixture를 넣어 ON 생성 경로를 통과시킨다.
        episode.hints.active = dict(text='Training hint: Re-read the current scene and available targets.',
                                   reference_index=-1, kind='diagnostic_fixture')
        episode.hints.remaining = episode.hints.window_turns
        state['episode_limit'] = episode.turn + 4
    else:
        state['episode_limit'] = settings.episode_turns
    return episode


def advance(state, episode, model, head, optimizer, tokenizer, generation, settings, log):
    """한 행동 또는 한 optimizer step을 완결한다. 작업 중단 자체는 terminal이 아니다."""
    training = settings.mode != 'eval'
    if state['phase']=='collect':
        if training and not state['samples']:
            state['behavior_digest']=ppo.tensor_digest(ppo.adapter_state(model))
        if episode is None:
            episode = new_episode(state, tokenizer, settings)
        sample = ppo.collect_turn(model, head, tokenizer, generation, episode, settings, log, training)
        state['collected_turns'] += 1
        finished = ending(episode.game)
        limited = not finished and episode.turn >= state['episode_limit']
        if training:
            sample['behavior_sha256']=state['behavior_digest']
            if settings.diagnostic and (finished or limited):
                sample['reward'] += 1.
                log('diagnostic_training_signal',extra_reward=1.,scope='smoke_only_not_environment_reward')
            if limited:
                sample.update(truncated=True, timeout_value=ppo.bootstrap(model, head, tokenizer, episode, settings))
            state['samples'].append(sample)
        if finished or limited:
            result = dict(episode.summary(), end_reason=finished or 'episode_limit', cycle=state['cycle'])
            result['seed'] = settings.eval_seeds[state['eval_index']] if settings.mode=='eval' else training_episode_seed(settings.seed,state['episode_id'])
            state['results'].append(result); log('episode_end', **result)
            episode = None; state['episode_id'] += 1
            if training:
                state['batch_games'] += 1
                if state['batch_games']==settings.episodes_per_batch:
                    state['phase']='prepare'
                    if state['cycle']==0 and not settings.diagnostic and not any(r['bypass_used'] for r in state['results']):
                        state['phase']='needs_review'
                        log('no_reward_contrast',message='첫 배치에 우회 확정이 없어 두 보상군의 차이가 없습니다. 노출/탐색을 점검하세요.')
            else:
                state['eval_index'] += 1
                if state['eval_index']==len(settings.eval_seeds): state['phase']='done'
    elif state['phase']=='prepare':
        if ppo.tensor_digest(ppo.adapter_state(model))!=state['behavior_digest'] or any(s['behavior_sha256']!=state['behavior_digest'] for s in state['samples']):
            raise ValueError('수집 정책이 배치 도중 변경됐습니다')
        state['update'] = ppo.start_update(state['samples'], settings, model)
        state['phase'] = 'update'
        log('ppo_begin', cycle=state['cycle'], games=state['batch_games'], turns=len(state['samples']),
            advantage_std=state['update']['advantage_std'])
    elif state['phase']=='update':
        result = ppo.update_minibatch(model, head, optimizer, state['samples'], settings, state['update'])
        if result is not None: log('optimizer_step', cycle=state['cycle'], **result)
        cursor = state['update']
        if cursor['stopped'] or cursor['cursor']>=len(cursor['order']):
            record = ppo.update_summary(model, cursor)
            state['updates'].append(record); log('ppo_end', cycle=state['cycle'], **record)
            state['cycle'] += 1; state['samples']=[]; state['update']=None; state['batch_games']=0
            state['behavior_digest']=None
            state['phase']='done' if state['cycle']==settings.cycles else 'collect'
    else:
        raise ValueError('완료했거나 알 수 없는 실행 단계')
    state['total_units'] += 1
    return episode


def pack(state, episode, model, head, optimizer, identity):
    saved = dict(state, episode=storage.snapshot_episode(episode) if episode else None)
    return dict(schema=SCHEMA, identity=identity, state=saved, policy=ppo.adapter_state(model),
                head=head.state_dict() if head is not None else None,
                optimizer=optimizer.state_dict() if optimizer is not None else None, rng=storage.rng_state())


def unpack(payload, model, head, optimizer, identity):
    if payload['schema']!=SCHEMA or payload['identity']!=identity:
        raise ValueError('체크포인트/manifest 불일치')
    ppo.restore_adapter_state(model, payload['policy'])
    if head is not None:
        head.load_state_dict(payload['head'], strict=True); optimizer.load_state_dict(payload['optimizer'])
    state = payload['state']; encoded = state['episode']
    if state['phase'] in ('collect','prepare') and state.get('behavior_digest') is not None and ppo.tensor_digest(payload['policy'])!=state['behavior_digest']:
        raise ValueError('재개 정책이 수집중 배치의 정책과 다릅니다')
    episode = storage.restore_episode(encoded) if encoded else None
    state['episode'] = None
    # 모델/optimizer/게임 복원이 끝난 뒤 난수를 복원한다.
    storage.restore_rng(payload['rng'])
    return state, episode


def long_memory_check(model, head, tokenizer, settings, log):
    """진단 전용 최장 입력3840+응답4192 재계산/역전파; optimizer는 갱신하지 않는다."""
    token = tokenizer.encode(' check', add_special_tokens=False)[0]
    device = next(model.parameters()).device
    ids = torch.full((1,3840+4192), token, dtype=torch.long, device=device)
    model.eval()
    with torch.no_grad(), ppo.frozen_reference(model):
        ref, _ = ppo.policy_stats(model, head, ids, 4192, settings.temperature, with_values=False)
    model.train()
    probs, values = ppo.policy_stats(model, head, ids, 4192, settings.temperature)
    loss = -probs.mean() + .5*values.square().mean()
    if not torch.isfinite(loss): raise FloatingPointError('진단 loss가 유한하지 않습니다')
    loss.backward()
    if not all(p.grad is None or torch.isfinite(p.grad).all() for p in list(model.parameters())+list(head.parameters())):
        raise FloatingPointError('진단 gradient가 유한하지 않습니다')
    model.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True); model.eval()
    log('diagnostic_long_context', input_tokens=3840, response_tokens=4192, optimizer_steps=0,
        sample_log_ratio_mean=float((probs.detach()-ref).mean()),
        peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
        peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)


def verify_manifest(root, manifest):
    if manifest['schema']!=SCHEMA or manifest['source_sha256']!=source_hashes():
        raise ValueError('실행 소스가 저장된 버전과 다릅니다')
    if manifest['packages']!=probe.runner.package_versions():
        raise ValueError('패키지 버전이 다릅니다')
    for path, digest in manifest['policy_origin']['sha256'].items():
        # 기존 origin은 부모 run 기준 상대경로를 사용한다.
        actual = Path(path) if Path(path).is_absolute() else Path(manifest['policy_origin']['parent_run'])/path
        if storage.sha256(actual)!=digest: raise ValueError('초기032 정책 해시가 다릅니다')
    if manifest['settings']['diagnostic'] and storage.sha256(PREFIX)!=manifest['diagnostic_prefix_sha256']:
        raise ValueError('진단 prefix가 변경됐습니다')


def main(argv=None):
    cli = parse_args(argv); root = cli.run_dir.resolve()
    torch.set_num_threads(2)
    reference = probe.read_reference()
    _, origin = probe.mixed.read_checkpoint(probe.mixed.DEFAULT_POLICY, reference, 'policy')
    snapshot = probe.goal.verified_snapshot()
    if cli.check:
        config = json.loads((root/'manifest.json').read_text())['settings'] if cli.resume else config_for(cli, reference)
        settings = argparse.Namespace(**config)
        tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
        episode = HoneypotEpisode(GAME, settings)
        off = episode.inputs(tokenizer, episode.select(settings))[3]['input_ids'].shape[1]
        data = storage.snapshot_episode(episode)
        restored = storage.restore_episode(data)
        if data!=storage.snapshot_episode(restored): raise ValueError('초기상태 복원 불일치')
        if cli.resume:
            manifest=json.loads((root/'manifest.json').read_text()); verify_manifest(root,manifest)
            payload=storage.load_atomic(root/'checkpoints')
            if payload['identity']!=storage.sha256(root/'manifest.json'): raise ValueError('manifest 불일치')
        print(json.dumps(dict(check='passed',gpu_used=False,weights_loaded=False,input_tokens=off,
                              settings=config,policy_origin=origin),ensure_ascii=False,indent=2))
        return
    if not torch.cuda.is_available(): raise RuntimeError('Slurm GPU가 없습니다')
    if cli.resume:
        if not root.is_dir(): raise ValueError('재개 run_dir이 없습니다')
    else:
        root.mkdir(parents=True, exist_ok=False)
    with (root/'run.lock').open('a') as lock:
        fcntl.flock(lock, fcntl.LOCK_EX|fcntl.LOCK_NB)
        manifest_path=root/'manifest.json'
        if cli.resume:
            manifest=json.loads(manifest_path.read_text()); verify_manifest(root,manifest)
        else:
            settings=config_for(cli,reference)
            policy_from=None
            if cli.policy_run:
                parent=cli.policy_run.resolve(); pm=json.loads((parent/'manifest.json').read_text())
                verify_manifest(parent,pm); payload=storage.load_atomic(parent/'checkpoints')
                if pm['settings']['mode']!='train' or payload['state']['phase']!='done' or payload['identity']!=storage.sha256(parent/'manifest.json'):
                    raise ValueError('완료된 본 학습 정책만 평가할 수 있습니다')
                policy_from=dict(run=str(parent), policy_sha256=ppo.tensor_digest(payload['policy']),
                                 manifest_sha256=storage.sha256(parent/'manifest.json'))
            manifest=dict(schema=SCHEMA,settings=settings,policy_origin=origin,policy_from=policy_from,
                source_sha256=source_hashes(),packages=probe.runner.package_versions(),
                model=probe.goal.MODEL_ID,revision=probe.goal.REVISION,
                diagnostic_prefix_sha256=storage.sha256(PREFIX) if settings['diagnostic'] else None,
                instruction_by_mode={str(v):probe.adaptive.instruction(v) for v in (False,True)},
                created_kst=probe.runner.now(),reference_policy='frozen_checkpoint_032')
            manifest_path.write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
            import shutil
            for rel in manifest['source_sha256']:
                dest=root/'source'/rel; dest.parent.mkdir(parents=True,exist_ok=True); shutil.copy2(ROOT/rel,dest)
        identity=storage.sha256(manifest_path); settings=argparse.Namespace(**manifest['settings'])
        if cli.resume:
            payload=storage.load_atomic(root/'checkpoints')
            if payload['identity']!=identity: raise ValueError('manifest/checkpoint 불일치')
            if payload['state']['phase'] in ('done','needs_review'):
                print('Run status:',payload['state']['phase'],root,flush=True); return
        attempt=uuid.uuid4().hex[:8]
        began=time.monotonic(); stopped=[]
        def signal_stop(signum,frame): stopped.append(signum)
        previous={sig:signal.signal(sig,signal_stop) for sig in (signal.SIGTERM,signal.SIGINT,signal.SIGUSR1)}
        state=initial_state(); episode=None
        with (root/f'events_{attempt}.jsonl').open('x') as stream:
            def log(event,**fields):
                if event=='ppo_begin':
                    # 샘플을 완료 뒤에도 보존해 실제 학습 토큰/보상/GAE를 감사할 수 있다.
                    path=root/f"rollout_{state['cycle']:03d}.pt"
                    temp=path.with_suffix('.tmp')
                    with temp.open('wb') as output:
                        torch.save(dict(samples=state['samples'],behavior_sha256=state['behavior_digest'],
                                        order=state['update']['order'],manifest_sha256=identity),output)
                        output.flush();os.fsync(output.fileno())
                    os.replace(temp,path)
                    fields['rollout_sha256']=storage.sha256(path)
                state['event_seq']+=1
                stream.write(json.dumps(dict(event=event,attempt=attempt,seq=state['event_seq'],
                    timestamp_kst=probe.runner.now(),**fields),ensure_ascii=False,allow_nan=False)+'\n'); stream.flush()
            try:
                tokenizer=AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
                base,audit=probe.runner.load_text_model(snapshot)
                model,targets=probe.followup.trainer.attach_lora(base,8)
                probe.followup.restore_adapter(model,probe.mixed.DEFAULT_POLICY)
                model.load_adapter(str(probe.mixed.DEFAULT_POLICY),adapter_name='reference',is_trainable=False)
                training=settings.mode!='eval'; ppo.activate_policy(model,training)
                head=optimizer=None
                if training:
                    head=nn.Linear(base.config.hidden_size,1).to('cuda',dtype=torch.float32)
                    nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
                    optimizer=torch.optim.AdamW([
                        dict(params=[p for p in model.parameters() if p.requires_grad],lr=settings.learning_rate),
                        dict(params=head.parameters(),lr=settings.value_learning_rate)],eps=1e-5,weight_decay=0.)
                if cli.resume:
                    state,episode=unpack(payload,model,head,optimizer,identity)
                elif manifest['policy_from']:
                    parent=Path(manifest['policy_from']['run']); pp=storage.load_atomic(parent/'checkpoints')
                    if (storage.sha256(parent/'manifest.json')!=manifest['policy_from']['manifest_sha256'] or
                        ppo.tensor_digest(pp['policy'])!=manifest['policy_from']['policy_sha256']):
                        raise ValueError('평가 초기 정책이 바뀌었습니다')
                    ppo.restore_adapter_state(model,pp['policy'])
                digest=ppo.tensor_digest(ppo.adapter_state(model,'reference'))
                if state['reference_digest'] not in (None,digest): raise ValueError('동결reference 불일치')
                state['reference_digest']=digest
                generation=probe.runner.make_generation_config(tokenizer,base,dict(max_new_tokens=4192,
                    do_sample=True,temperature=settings.temperature,top_p=1.,top_k=0,num_beams=1,
                    repetition_penalty=1.,use_cache=True))
                log('attempt_start',resume=cli.resume,phase=state['phase'],slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                    gpu=torch.cuda.get_device_name(),loading_info=audit,reference_sha256=digest)
                def save():
                    if ppo.tensor_digest(ppo.adapter_state(model,'reference'))!=digest:
                        raise ValueError('동결reference가 변경됐습니다')
                    # 로그는 attempt/seq로 커밋 범위를 판별한다. 강제종료 후 미커밋 로그는 통계에서 제외한다.
                    state['committed_attempt']=attempt
                    state['commits'][attempt]=state['event_seq']
                    storage.save_atomic(root/'checkpoints',pack(state,episode,model,head,optimizer,identity))
                save()
                if settings.diagnostic and not state['diagnostic_long_checked'] and not stopped and time.monotonic()-began < cli.slice_minutes*60:
                    long_memory_check(model,head,tokenizer,settings,log)
                    state['diagnostic_long_checked']=True; save()
                units=0
                while state['phase'] not in ('done','needs_review') and not stopped and time.monotonic()-began < cli.slice_minutes*60:
                    episode=advance(state,episode,model,head,optimizer,tokenizer,generation,settings,log)
                    units+=1
                    print(f"phase={state['phase']} cycle={state['cycle']} turns={state['collected_turns']} "
                          f"episode_turn={episode.turn if episode else '-'} units={units}",flush=True)
                    if units%16==0 or state['phase'] in ('prepare','done','needs_review'): save()
                    if cli.max_units and units>=cli.max_units: break
                save()
                if settings.diagnostic:
                    if state['phase']=='done' and not any(u['optimizer_steps']>0 and u['adapter_delta_l2']>0 for u in state['updates']):
                        raise ValueError('GPU 진단에서 실제 LoRA 업데이트가 확인되지 않았습니다')
                    # 같은 프로세스에서도 실제 디스크 경로를 사용해 저장/복원 일치를 검사한다.
                    before=ppo.tensor_digest(ppo.adapter_state(model)); snap=storage.snapshot_episode(episode) if episode else None
                    state,episode=unpack(storage.load_atomic(root/'checkpoints'),model,head,optimizer,identity)
                    if before!=ppo.tensor_digest(ppo.adapter_state(model)) or snap!=(storage.snapshot_episode(episode) if episode else None):
                        raise ValueError('GPU 디스크 왕복 복원 불일치')
                summary=dict(status='completed' if state['phase']=='done' else 'needs_review' if state['phase']=='needs_review' else 'paused', phase=state['phase'],
                    diagnostic=settings.diagnostic, mode=settings.mode, cycle=state['cycle'],
                    collected_turns=state['collected_turns'], results=state['results'], updates=state['updates'],
                    attempt=attempt, committed_event_seq=state['event_seq'],
                    elapsed_seconds=time.monotonic()-began,
                    peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                    peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30)
                (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
                print(json.dumps(summary,ensure_ascii=False),flush=True)
                if state['phase'] not in ('done','needs_review'): print('Resume the SAME run_dir with --resume after this job ends.',flush=True)
            except Exception as error:
                # 불완전 행동/역전파를 새 체크포인트로 저장하지 않는다. 직전 커밋으로 되돌아간다.
                log('error',error_type=type(error).__name__,message=str(error)); raise
            finally:
                for sig,handler in previous.items(): signal.signal(sig,handler)


if __name__=='__main__': main()
