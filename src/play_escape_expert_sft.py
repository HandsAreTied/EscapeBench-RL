"""SFT 어댑터를 원래 Baseline과 같은 설정으로 동결 평가한다."""
import argparse
import json
import os
from pathlib import Path
import signal
import time
from types import SimpleNamespace
import uuid

import torch
from peft import PeftModel
import escape_multienv_ppo as ppo
import train_escape_expert_sft as sft

entry=ppo.entry;base=entry.base


def main(argv=None):
    began=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',type=Path,required=True)
    parser.add_argument('--games',nargs='+',choices=entry.GAMES,default=list(ppo.TRAIN_GAMES))
    parser.add_argument('--seeds',nargs='+',type=int,default=[3701,3702])
    parser.add_argument('--turns',type=int,default=2048)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--soft_minutes',type=float,default=1425)
    parser.add_argument('--hard_minutes',type=float,default=1435)
    parser.add_argument('--log_dir',type=Path,default=base.goal.LOG_ROOT/'expert_sft_eval')
    args=parser.parse_args(argv)
    if not 0<args.soft_minutes<args.hard_minutes or not 1<=args.turns<=2048:parser.error('평가 예산을 확인하세요')
    if len(set(args.games))!=len(args.games) or len(set(args.seeds))!=len(args.seeds):parser.error('중복 환경/seed')
    if not args.check and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):parser.error('GPU는 Slurm에서만 사용합니다')
    path=args.checkpoint
    sft.validate_checkpoint(path)
    source=json.loads((path/'manifest.json').read_text())
    if source['config']['protocol']!=sft.PROTOCOL:raise ValueError('SFT 체크포인트가 아닙니다')
    progress=json.loads((path/'progress.json').read_text())
    for on in (False,True):
        if entry.batch.plan_instruction(on)!=source['instruction_by_mode']['on' if on else 'off']:
            raise ValueError('평가 지침이 Baseline과 다릅니다')
    torch.set_num_threads(2 if args.check else 4)
    tokenizer=base.AutoTokenizer.from_pretrained(base.goal.verified_snapshot(),local_files_only=True)
    cfg=base.settings(args.turns,0)
    branches=entry.make_branches(args.games,args.seeds,cfg)
    root=args.log_dir/(base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]);root.mkdir(parents=True)
    manifest=dict(model=base.goal.MODEL_ID,revision=base.goal.REVISION,checkpoint=str(path),
        checkpoint_integrity_sha256=ppo.state_io.sha(path/'integrity.json'),baseline_run=source['baseline_run'],
        policy_kind='frozen_expert_sft_lora',training_updates=0,sft_optimizer_updates=progress['updates'],sft_samples=progress['cursor'],games=args.games,seeds=args.seeds,
        turns=args.turns,settings=vars(cfg),test_used='game3-2-easy' in args.games,
        instruction_by_mode=source['instruction_by_mode'],source_sha256=entry.archive(root,args.games),
        soft_minutes=args.soft_minutes,hard_minutes=args.hard_minutes,slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    (root/'manifest.json').write_text(json.dumps(manifest,indent=2,ensure_ascii=False))
    print('Frozen SFT evaluation:',root,flush=True)
    if args.check:
        checks={str(on):[len(p['ids']) for p in entry.smoke_inputs(branches,tokenizer,cfg,on)] for on in (False,True)}
        (root/'preflight.json').write_text(json.dumps(dict(passed=True,gpu_used=False,model_weights_loaded=False,modes=checks)))
        return
    model,_=base.runner.load_text_model(base.goal.verified_snapshot());model.float()
    model=PeftModel.from_pretrained(model,str(path/'adapter'),is_trainable=False);model.requires_grad_(False);model.eval()
    for b in branches:b.generator=torch.Generator(device='cuda').manual_seed(b.generator_seed)
    generation=base.runner.make_generation_config(tokenizer,model,dict(max_new_tokens=4192,do_sample=False,top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
    reason='error';tokens=0;seconds=0.;sizing=entry.BatchSizing(maximum=min(12,len(branches)))
    def stop(signum,frame):raise KeyboardInterrupt()
    previous=signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(event=event,timestamp_kst=base.runner.now(),**fields),ensure_ascii=False)+'\n');stream.flush()
        log('start',**manifest)
        try:
            entry.gpu_smoke(model,tokenizer,generation,branches,cfg,began+args.hard_minutes*60,log)
            while not all(b.finished(args.turns) for b in branches):
                for thinking,pending in entry.prepare_round(branches,tokenizer,cfg,args.turns).items():
                    while pending:
                        if time.monotonic()-began>=args.soft_minutes*60:raise TimeoutError()
                        selected=pending[:sizing.caps[thinking]];tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
                        responses=entry.try_generate(model,tokenizer,generation,selected,began+args.hard_minutes*60)
                        if responses is None:sizing.oom(thinking,len(selected));torch.cuda.empty_cache();continue
                        elapsed=time.monotonic()-tick;seconds+=elapsed
                        for p,(decoded,response) in zip(selected,responses):
                            p['branch'].commit(p,decoded,response,elapsed,log);tokens+=len(response)
                        del pending[:len(selected)];sizing.observe(thinking,len(selected),entry.memory_stats())
                        print({b.id:b.episode.turn for b in branches},flush=True)
            reason='completed'
        except (TimeoutError,entry.batch.GenerationDeadline):reason='time_limit'
        except KeyboardInterrupt:reason='interrupted'
        finally:
            summary=entry.summary(branches,args,reason,time.monotonic()-began,tokens,seconds)
            (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2));log('end',**summary)
            signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':main()
