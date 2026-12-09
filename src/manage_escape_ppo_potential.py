"""새 보상 다환경 PPO의 별도 재개/동결평가 진입점. 제출된 학습 실행기는 변경하지 않는다."""
import argparse
from contextlib import contextmanager, redirect_stdout
from dataclasses import asdict
import json
import os
from pathlib import Path
import signal
import time
import uuid

import torch
from torch import nn

import train_escape_ppo_qwen35_9b_potential as potential
import play_escape_qwen35_9b_multienv_eval as frozen

original, ppo = potential.original, potential.ppo
entry, base = potential.entry, potential.base


@contextmanager
def checkpoint_protocol():
    previous = ppo.PROTOCOL
    ppo.PROTOCOL = potential.PROTOCOL
    try:
        yield
    finally:
        ppo.PROTOCOL = previous


def read_checkpoint(path):
    # 무결성/소스/모델/revision/Train 분리 검사를 기존 reader 그대로 적용한다.
    with checkpoint_protocol():
        result = ppo.read_training(path)
    _, manifest, env, state = result
    args = argparse.Namespace(**manifest['settings'])
    if getattr(args, 'single_trajectory', False):
        raise ValueError('이 실행기는 다환경 학습 checkpoint만 지원합니다')
    if manifest.get('reward_config') != asdict(potential.reward_config(args)):
        raise ValueError('저장된 보상 설정 불일치')
    cfg = base.settings(args.episode_turns, 0)
    if manifest.get('agent_settings') != vars(cfg):
        raise ValueError('에이전트 설정이 달라졌습니다')
    baseline = json.loads((original.BASELINE/'manifest.json').read_text())
    if manifest.get('instruction_by_mode') != baseline['instruction_by_mode']:
        raise ValueError('Baseline 프롬프트 불일치')
    branches = [x['branch'] for x in env['branches']]
    expected = {(game, seed) for game in ppo.TRAIN_GAMES for seed in args.train_seeds}
    if len(branches) != len(expected) or {(b.game_name, b.seed) for b in branches} != expected:
        raise ValueError('학습 환경/seed 불일치')
    for b in branches:
        if not isinstance(b, potential.PotentialBranch) or asdict(b.reward_config) != manifest['reward_config']:
            raise ValueError('환경 보상 설정 불일치')
    runtime = env['runtime']
    if runtime['phase'] not in ('collect', 'ready'):
        raise ValueError('안전한 수집/업데이트 경계가 아닙니다')
    counts = {b.id: 0 for b in branches}
    for sample in runtime['samples']:
        if sample['branch_id'] not in counts or sample['policy_version'] != runtime['update']:
            raise ValueError('부분 rollout의 정책/branch 불일치')
        counts[sample['branch_id']] += 1
    if any(n > args.rounds for n in counts.values()) or (
            runtime['phase'] == 'ready' and any(n != args.rounds for n in counts.values())):
        raise ValueError('부분 rollout 길이 불일치')
    return result


def resume_args(manifest, runtime, cli):
    # CLI는 학습률/보상/seed 변경을 받지 않는다. 원래 총 업데이트 예산까지 이어간다.
    args = argparse.Namespace(**manifest['settings'])
    target = manifest.get('planned_total_updates', args.updates)
    args.updates = target - runtime['update']
    if args.updates <= 0:
        raise ValueError('이미 계획한 업데이트를 모두 완료했습니다')
    args.check, args.resume = cli.check, None
    args.soft_minutes, args.hard_minutes = cli.soft_minutes, cli.hard_minutes
    args.log_dir = cli.log_dir
    return args, target


def verify_fingerprints(env, tokenizer, cfg):
    with open(os.devnull, 'w') as sink, redirect_stdout(sink):
        actual = original.fingerprints([x['branch'] for x in env['branches']], tokenizer, cfg)
    if actual != env['runtime'].get('fingerprints'):
        raise ValueError('복원된 세계 상태/다음 입력/Plan/힌트가 다릅니다')


def resume_main(argv):
    parser = argparse.ArgumentParser(description='새 보상 다환경 PPO의 남은 예산 재개')
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--soft_minutes', type=float, default=50)
    parser.add_argument('--hard_minutes', type=float, default=55)
    parser.add_argument('--log_dir', type=Path, default=base.goal.LOG_ROOT/'ppo_potential_resume')
    cli = parser.parse_args(argv)
    if not 0 < cli.soft_minutes < cli.hard_minutes:
        parser.error('0 < soft_minutes < hard_minutes가 필요합니다')
    began = time.monotonic()
    path, old, env, state = read_checkpoint(cli.checkpoint)
    args, target = resume_args(old, env['runtime'], cli)
    if not cli.check and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        parser.error('GPU 실행은 Slurm에서만 가능합니다')
    torch.set_num_threads(2 if cli.check else 4)
    tokenizer = base.AutoTokenizer.from_pretrained(base.goal.verified_snapshot(), local_files_only=True)
    cfg = base.settings(args.episode_turns, 0)
    verify_fingerprints(env, tokenizer, cfg)
    root = args.log_dir/(base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    manifest = dict(old, planned_total_updates=target,
                    policy_origin=dict(resume=str(path), completed_updates=env['runtime']['update']),
                    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
                    source_sha256=potential.archive(root), slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    for name in ('scripts/run_escape_ppo_potential_resume.sh', 'scripts/run_escape_ppo_potential_eval.sh',
                 'tests/test_escape_potential_lifecycle.py'):
        dest=root/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        entry.shutil.copy2(base.WORKSPACE/name,dest)
        manifest['source_sha256'][name]=ppo.state_io.sha(base.WORKSPACE/name)
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Potential PPO resume:', root, flush=True)
    if cli.check:
        report=dict(passed=True,gpu_used=False,model_weights_loaded=False,
                    completed_updates=env['runtime']['update'],remaining_updates=args.updates,
                    pending_samples=len(env['runtime']['samples']),phase=env['runtime']['phase'],
                    fingerprints_match=True)
        (root/'preflight.json').write_text(json.dumps(report,indent=2));print(report,flush=True)
        return
    # 재개는 2448과 같은 단일 CUDA 장치. 다른 GPU 수의 RNG를 조용히 버리지 않는다.
    if torch.cuda.device_count()!=1 or len(state['cuda_rng'])!=1:
        raise ValueError('단일 GPU에서 저장된 RNG를 단일 GPU로 재개해야 합니다')
    with potential.isolated_protocol(args), (root/'events.jsonl').open('x') as stream:
        def log(event, **fields):
            stream.write(json.dumps(dict(event=event,timestamp_kst=base.runner.now(),**fields),ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        log('start',**manifest)
        model,mapping=potential.load_model(args.compute_dtype)
        model,_=original.lora.attach_lora(model,args.lora_rank)
        head=nn.Linear(model.config.hidden_size,1).to('cuda',dtype=torch.float32)
        optimizer=torch.optim.AdamW([
            dict(params=[p for p in model.parameters() if p.requires_grad],lr=args.learning_rate),
            dict(params=head.parameters(),lr=args.value_learning_rate)],eps=1e-5,weight_decay=0.)
        branches=ppo.restore_training(path,model,head,optimizer,env,state,'cuda')
        model.eval();head.eval()
        generation=base.runner.make_generation_config(tokenizer,model,dict(max_new_tokens=4192,
            do_sample=False,top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
        log('model_ready',restored=True,device_map=mapping,optimizer_state_count=len(optimizer.state))
        # 복원 후 RNG를 소비하는 진단을 끼우지 않고 기존 수집/GAE/업데이트 루프를 사용한다.
        previous=signal.signal(signal.SIGTERM,lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
        try:
            report=original.train(model,head,optimizer,tokenizer,generation,branches,cfg,args,
                                  root,manifest,env['runtime'],log,began)
            if report['reason'] not in ('completed','soft_time_limit','time_limit','interrupted'):
                raise RuntimeError('재개 실패: '+report['reason'])
        finally:
            signal.signal(signal.SIGTERM,previous)


def eval_main(argv):
    parser=argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--checkpoint',type=Path,required=True)
    known,_=parser.parse_known_args(argv)
    # 검증을 생략하지 않고 새 보상 프로토콜만 허용한다. 평가는 기존 Baseline 보상 기록을 쓴다.
    read_checkpoint(known.checkpoint)
    with checkpoint_protocol():
        frozen.main(['--games','game1-1-easy','game2-1-easy','game3-2-easy',
                     '--seeds','1601','1602','1603','1604','--turns','2048',
                     '--log_dir',str(base.goal.LOG_ROOT/'ppo_potential_eval')]+argv)


def main(argv=None):
    import sys
    argv=list(sys.argv[1:] if argv is None else argv)
    if not argv or argv[0] not in ('resume','eval'):
        raise SystemExit('사용법: manage_escape_ppo_potential.py {resume|eval} --checkpoint PATH [--check]')
    (resume_main if argv[0]=='resume' else eval_main)(argv[1:])


if __name__=='__main__':
    main()
