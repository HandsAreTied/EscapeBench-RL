"""세 환경 Baseline: 기존 로그 CPU 복구, 상태/RNG 주기 저장, 체크포인트 재개."""
import argparse
import contextlib
import copy
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace
import uuid

import torch
import escape_batch_resume as resume

entry = resume.entry
base = entry.base
batch = entry.batch


def arguments(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    source = p.add_mutually_exclusive_group()
    source.add_argument('--resume', type=Path, help='자체 생성한 checkpoint 폴더 또는 LATEST가 있는 폴더')
    source.add_argument('--recover_run', type=Path, help='기존 초기 실행의 로그를 CPU로 검증/복원')
    p.add_argument('--check', action='store_true')
    p.add_argument('--continuation_seed', type=int)
    p.add_argument('--games', nargs='+', choices=entry.GAMES)
    p.add_argument('--seeds', nargs='+', type=int)
    p.add_argument('--turns', type=int)
    p.add_argument('--max_batch', type=int)
    p.add_argument('--memory_target', type=float)
    p.add_argument('--soft_minutes', type=float, default=1425)
    p.add_argument('--hard_minutes', type=float, default=1435)
    p.add_argument('--checkpoint_turns', type=int, default=64)
    p.add_argument('--checkpoint_seconds', type=float, default=300)
    p.add_argument('--log_dir', type=Path, default=base.goal.LOG_ROOT/'batch_scenarios_resume')
    a = p.parse_args(argv)
    if a.recover_run and not a.check:
        p.error('--recover_run은 --check와 함께 CPU 검증 후 checkpoint를 만듭니다')
    if a.continuation_seed is not None and (not a.resume or not 0 <= a.continuation_seed < 2**32):
        p.error('continuation_seed는 --resume에서만 0~2**32-1로 지정합니다')
    if not (math.isfinite(a.soft_minutes) and math.isfinite(a.hard_minutes)
            and 0 < a.soft_minutes < a.hard_minutes and a.checkpoint_turns > 0
            and math.isfinite(a.checkpoint_seconds) and a.checkpoint_seconds > 0):
        p.error('시간/체크포인트 주기를 확인하세요')
    return a


def protocol_args(args, source=None):
    """재개 시 과제/seed/턴/배치 설정은 원본 고정. 실행 시간만 새 할당 기준이다."""
    defaults = dict(games=list(entry.GAMES), seeds=[1601,1602,1603,1604], turns=2048,
                    max_batch=12, memory_target=.82)
    for key, default in defaults.items():
        specified = getattr(args, key)
        value = source[key] if source else default if specified is None else specified
        if source and specified is not None and specified != value:
            raise ValueError(f'재개 조건 변경 금지: {key}')
        setattr(args, key, value)
    if (len(set(args.games)) != len(args.games) or len(set(args.seeds)) != len(args.seeds)
            or any(not 0 <= s < 2**32 for s in args.seeds) or not 1 <= args.turns <= 4096
            or not 1 <= args.max_batch <= 32 or not .5 <= args.memory_target <= .88):
        raise ValueError('잘못된 평가 설정')


def archive(root, games):
    hashes = entry.archive(root, games)
    for name in ('scripts/run_escape_qwen35_9b_batch_resume.sh',
                 'tests/test_escape_batch_resume.py', 'docs/BATCH_RESUME.md'):
        path = base.WORKSPACE/name
        dest = root/'source'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        entry.shutil.copy2(path,dest)
        hashes[name] = resume.sha(path)
    return hashes


def run_loop(model, tokenizer, generation, branches, cfg, args, root, manifest, origin,
             log, deadline, soft_deadline, sizing, runtime=None):
    """기존 배치 생성/환경 처리 규칙을 유지하고 완결 배치 경계에만 저장한다."""
    runtime = runtime or {}
    batch_id = runtime.get('next_batch_id', 0)
    total_tokens = generation_seconds = 0
    start_turns = sum(b.episode.turn for b in branches)
    began = time.monotonic()
    saved_turns, saved_at = start_turns, began
    safe_boundary = True
    reason = 'error'
    telemetry_tick = -float('inf')

    def checkpoint():
        state = dict(next_batch_id=batch_id, caps=sizing.caps)
        path = resume.save_checkpoint(root/'checkpoints', branches, manifest, origin, state)
        log('checkpoint', path=str(path), next_turns={b.id:b.episode.turn for b in branches})
        return path

    checkpoint()
    try:
        while True:
            if all(b.finished(args.turns) for b in branches):
                reason='completed';break
            if time.monotonic() >= soft_deadline:
                reason='soft_time_limit';break
            groups = entry.prepare_round(branches, tokenizer, cfg, args.turns)
            for thinking, pending in groups.items():
                while pending:
                    if time.monotonic() >= soft_deadline:
                        raise TimeoutError('새 배치 시간 제한')
                    selected = pending[:sizing.caps[thinking]]
                    before_rng = [p['branch'].generator.get_state() for p in selected]
                    safe_boundary = False
                    tick = time.monotonic(); torch.cuda.reset_peak_memory_stats()
                    try:
                        responses = entry.try_generate(model, tokenizer, generation, selected, deadline)
                    except (batch.GenerationDeadline, KeyboardInterrupt):
                        for p, state in zip(selected, before_rng):
                            p['branch'].generator.set_state(state)
                        safe_boundary = True
                        raise
                    if responses is None:
                        safe_boundary = True
                        sizing.oom(thinking, len(selected)); gc.collect(); torch.cuda.empty_cache()
                        log('oom_retry', batch_id=batch_id, thinking=thinking, next_cap=sizing.caps[thinking])
                        continue
                    seconds=time.monotonic()-tick;stats=entry.memory_stats()
                    for p,(decoded,response) in zip(selected,responses):
                        p['branch'].commit(p,decoded,response,seconds,log)
                    del pending[:len(selected)]
                    safe_boundary = True
                    tokens = sum(len(response) for _,response in responses)
                    total_tokens += tokens; generation_seconds += seconds
                    fraction = sizing.observe(thinking,len(selected),stats)
                    telemetry = {}
                    if time.monotonic()-telemetry_tick >= 30:
                        telemetry=entry.utilization();telemetry_tick=time.monotonic()
                    log('batch',batch_id=batch_id,thinking=thinking,size=len(selected),seconds=seconds,
                        branch_ids=[p['branch'].id for p in selected],total_generated_tokens=tokens,
                        padded_input_tokens=max(len(p['ids']) for p in selected)*len(selected),
                        actual_input_tokens=sum(len(p['ids']) for p in selected),
                        next_cap=sizing.caps[thinking],working_memory_fraction=fraction,**stats,**telemetry)
                    batch_id += 1
                    print(f'batch={batch_id-1} size={len(selected)} thinking={thinking} seconds={seconds:.1f} '
                          f'turns={ {b.id:b.episode.turn for b in branches} }',flush=True)
                    turns=sum(b.episode.turn for b in branches)
                    if turns-saved_turns >= args.checkpoint_turns or time.monotonic()-saved_at >= args.checkpoint_seconds:
                        checkpoint();saved_turns=turns;saved_at=time.monotonic()
    except batch.GenerationDeadline:
        reason='generation_time_limit'
    except TimeoutError:
        reason='soft_time_limit'
    except KeyboardInterrupt:
        reason='interrupted';raise
    except Exception as error:
        log('error',error_type=type(error).__name__,message=str(error));raise
    finally:
        # 환경 commit 중 오류/중단이면 마지막 완전한 checkpoint를 유지한다.
        if safe_boundary and reason != 'error':
            checkpoint()
        report=entry.summary(branches,args,reason,time.monotonic()-began,total_tokens,generation_seconds)
        report.update(resume_origin=origin, start_environment_turns=start_turns,
                      session_environment_turns=sum(b.episode.turn for b in branches)-start_turns,
                      final_checkpoint_safe=safe_boundary)
        report['environment_turns_per_minute']=report['session_environment_turns']*60/max(report['elapsed_seconds'],1e-9)
        (root/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        log('end',**report)
    return report


def main(argv=None):
    began = time.monotonic()
    args = arguments(argv)
    if not args.check and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        raise ValueError('GPU 실행은 Slurm에서만 가능합니다. CPU 검증은 --check')
    torch.set_num_threads(2 if args.check else 4)
    snapshot = base.goal.verified_snapshot()
    tokenizer = base.AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    root = args.log_dir/(base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    print('Resumable baseline:',root,flush=True)
    data = None; source = None; origin = dict(kind='fresh_start')
    with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink):
        if args.recover_run:
            # 진행 로그는 콘솔 대신 파일에 남겨 원본 엔진 디버그 출력과 구분한다.
            with (root/'replay_progress.log').open('w') as progress:
                def notify(n):progress.write(f'verified_steps={n}\n');progress.flush()
                branches,source,origin = resume.replay(args.recover_run,tokenizer,notify)
        elif args.resume:
            data=resume.load_checkpoint(args.resume)
            source=data['manifest'];branches=[item['branch'] for item in data['branches']]
            origin=dict(kind='checkpoint_resume',checkpoint=data['path'],parent_origin=data['origin'],
                        continuation_seed=args.continuation_seed,
                        rng_policy='new_continuation_seed' if any(i['rng'] is None for i in data['branches']) else 'restored_generator_states')
        protocol_args(args, source)
        cfg=SimpleNamespace(**source['settings']) if source else base.settings(args.turns,0)
        if not source:
            branches=entry.make_branches(args.games,args.seeds,cfg)
        fingerprints={b.id:resume.branch_fingerprint(b,tokenizer,cfg) for b in branches}
    manifest=dict(source or {}, mode='full_episode_frozen_batch_resumable',model=base.goal.MODEL_ID,
                  revision=base.goal.REVISION,adapter_loaded=False,training_updates=0,policy_kind='base_model',
                  settings=vars(cfg),games=args.games,seeds=args.seeds,turns=args.turns,
                  max_batch=args.max_batch,memory_target=args.memory_target,
                  soft_minutes=args.soft_minutes,hard_minutes=args.hard_minutes,
                  checkpoint_turns=args.checkpoint_turns,checkpoint_seconds=args.checkpoint_seconds,
                  checkpoint=None,resume_origin=None if origin['kind']=='fresh_start' else origin,
                  source_sha256=archive(root,args.games),slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  invocation={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                  start_turns={b.id:b.episode.turn for b in branches},
                  compute_dtype='float32',packages=base.runner.package_versions(),
                  model_verification_sha256=resume.sha(base.goal.VERIFICATION),
                  instruction_by_mode={name:batch.plan_instruction(on) for name,on in [('off',False),('on',True)]},
                  plan=dict(update='every_turn',max_chars=batch.PLAN_MAX_CHARS,clear='NONE',extra_calls=0),
                  reward_usage='logging_and_hint_tracking_only; no_numeric_reward_input; no_updates',
                  limitations='CPU tests do not establish CUDA resume output equivalence; old logs require a new continuation seed')
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    if args.check:
        # CUDA RNG는 CPU 검증에서 실행하지 않고 그대로 보관한다.
        rng_records={item['branch'].id:item for item in data['branches']} if data else None
        path=resume.save_checkpoint(root/'checkpoints',branches,manifest,origin,
                                    data['runtime'] if data else None,rng_records)
        restored=resume.load_checkpoint(path)
        with open(os.devnull,'w') as sink, contextlib.redirect_stdout(sink):
            for item in restored['branches']:
                b=item['branch']
                if resume.branch_fingerprint(b,tokenizer,cfg) != fingerprints[b.id]:
                    raise AssertionError('체크포인트 왕복 상태 불일치 '+b.id)
        report=dict(passed=True,gpu_used=False,model_weights_loaded=False,origin=origin,
                    checkpoint=str(path),fingerprints=fingerprints)
        (root/'preflight.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print('CPU check passed; checkpoint:',path,flush=True)
        return
    if data:
        branches=resume.attach_generators(data,continuation_seed=args.continuation_seed)
    else:
        for b in branches:b.generator=torch.Generator(device='cuda').manual_seed(b.generator_seed)
    sizing=entry.BatchSizing(args.max_batch,args.memory_target)
    if data and 'caps' in data['runtime']:sizing.caps=data['runtime']['caps']
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    previous=signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(event=event,timestamp_kst=base.runner.now(),**fields),ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        log('start',**manifest)
        try:
            deadline=began+args.hard_minutes*60
            model,audit=base.runner.load_text_model(snapshot)
            model.float();base.goal.freeze_base_model(model)
            if any(p.requires_grad for p in model.parameters()) or getattr(model,'peft_config',None):
                raise ValueError('동결 원본 모델만 허용합니다')
            generation=base.runner.make_generation_config(tokenizer,model,dict(max_new_tokens=4192,
                do_sample=False,top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
            entry.gpu_smoke(model,tokenizer,generation,branches,cfg,deadline,log)
            log('model_ready',trainable_parameters=0,compute_dtype=str(next(model.parameters()).dtype),loading_info=audit)
            run_loop(model,tokenizer,generation,branches,cfg,args,root,manifest,origin,log,
                     deadline,began+args.soft_minutes*60,sizing,data['runtime'] if data else None)
        finally:
            signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':main()
