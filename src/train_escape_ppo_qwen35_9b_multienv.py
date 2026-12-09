"""고정 Baseline 구성의 두 환경 PPO. 3-2는 학습/선택에서 제외한다."""
import argparse
from collections import Counter
import contextlib
import copy
import hashlib
import json
import math
import os
from pathlib import Path
import random
import signal
import time
from types import SimpleNamespace
import uuid

import torch
from torch import nn
import train_escape_ppo_qwen35 as lora
import escape_multienv_ppo as ppo

entry=ppo.entry;base=entry.base;batch=entry.batch
BASELINE=base.goal.LOG_ROOT/'batch_scenarios_baseline/20261129_234215_c603cbd0'


def parse_args(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--check',action='store_true');p.add_argument('--smoke',action='store_true')
    p.add_argument('--resume',type=Path)
    p.add_argument('--updates',type=int,default=32,help='이번 실행에서 추가할 업데이트 수')
    p.add_argument('--rounds',type=int,default=64,help='업데이트당 각 시행의 환경 행동 수')
    p.add_argument('--train_seeds',nargs='+',type=int,default=[2701,2702])
    p.add_argument('--seed',type=int,default=2718)
    p.add_argument('--episode_turns',type=int,default=2048)
    p.add_argument('--lora_rank',type=int,default=8)
    p.add_argument('--learning_rate',type=float,default=1e-6)
    p.add_argument('--value_learning_rate',type=float,default=1e-4)
    p.add_argument('--gamma',type=float,default=.995);p.add_argument('--gae_lambda',type=float,default=.95)
    p.add_argument('--kl_coef',type=float,default=.02);p.add_argument('--target_kl',type=float,default=.02)
    p.add_argument('--clip',type=float,default=.2);p.add_argument('--value_clip',type=float,default=.2)
    p.add_argument('--value_coef',type=float,default=.5);p.add_argument('--max_grad_norm',type=float,default=1.)
    p.add_argument('--ppo_epochs',type=int,default=1);p.add_argument('--minibatch_turns',type=int,default=4)
    p.add_argument('--soft_minutes',type=float,default=1425);p.add_argument('--hard_minutes',type=float,default=1435)
    p.add_argument('--log_dir',type=Path,default=base.goal.LOG_ROOT/'ppo_multienv')
    a=p.parse_args(argv)
    if a.smoke:a.rounds=1;a.updates=1;a.minibatch_turns=2
    if (any(getattr(a,k)<1 for k in ['updates','rounds','episode_turns','lora_rank','ppo_epochs','minibatch_turns'])
        or not a.train_seeds or len(set(a.train_seeds))!=len(a.train_seeds)
        or set(a.train_seeds)&{1601,1602,1603,1604}
        or any(not 0<=s<2**32 for s in a.train_seeds+[a.seed])
        or not all(math.isfinite(v) for v in vars(a).values() if isinstance(v,float))
        or not 0<a.soft_minutes<a.hard_minutes or not 0<a.gamma<=1 or not 0<=a.gae_lambda<=1
        or any(getattr(a,k)<=0 for k in ['learning_rate','value_learning_rate','target_kl','clip','value_clip','max_grad_norm'])
        or a.kl_coef<0 or a.value_coef<0):p.error('학습 설정/평가 seed 중복을 확인하세요')
    return a


def archive(root):
    hashes={}
    # Test3-2 환경/참조를 학습 산출물에 새로 복사하지 않는다.
    for game in ppo.TRAIN_GAMES:hashes.update(base.archive(root,game))
    for name in ['scripts/run_escape_ppo_qwen35_9b_multienv.sh','scripts/verify_escape_ppo_multienv.sh',
                 'tests/test_escape_multienv_ppo.py','docs/PPO_MULTIENV.md']:
        path=base.WORKSPACE/name;dest=root/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        entry.shutil.copy2(path,dest);hashes[name]=ppo.state_io.sha(path)
    return hashes


def fingerprints(branches,tokenizer,cfg):
    return {b.id:ppo.state_io.branch_fingerprint(b,tokenizer,cfg) for b in branches}


def reset_finished(branches,cfg,log):
    for i,b in enumerate(branches):
        if b.finished(cfg.eval_turns):
            result=b.result(cfg.eval_turns,'completed')
            log('training_episode_end',episode_id=b.episode.episode_id,**result)
            fresh=entry.ScenarioBranch(b.game_name,b.seed,entry.fresh_template(b.game_name,cfg))
            fresh.episode.episode_id=b.episode.episode_id+1;fresh.generator=b.generator
            branches[i]=fresh


def consume_batch(model,head,tokenizer,generation,prepared,cfg,update,deadline,log):
    responses=entry.try_generate(model,tokenizer,generation,prepared,deadline)
    if responses is None:return None
    device=next(model.parameters()).device;pending=[]
    for p,(decoded,response) in zip(prepared,responses):
        ids=torch.tensor([p['ids']+response],device=device)
        with torch.no_grad():
            old,value=ppo.policy_stats(model,head,ids,len(response))
            with model.disable_adapter():ref,_=ppo.policy_stats(model,head,ids,len(response),with_value=False)
        if not torch.isfinite(old).all() or not torch.isfinite(ref).all() or not torch.isfinite(value):
            raise FloatingPointError('수집 확률/가치가 유한하지 않습니다')
        pending.append((p,decoded,response,dict(input_ids=ids.cpu(),old_log_probs=old.cpu(),ref_log_probs=ref.cpu(),old_value=float(value))))
        del ids,old,ref,value
    samples=[]
    for p,decoded,response,stats in pending:
        b=p['branch'];event=b.commit(p,decoded,response,0.,lambda kind,**kw:log(kind,policy_version=update,**kw))
        terminal=event['actual_escape'];truncated=b.episode.turn>=cfg.eval_turns and not terminal
        sample=dict(**stats,game=b.game_name,branch_id=b.id,episode_id=b.episode.episode_id,
                    turn=event['turn'],reward=event['reward'],reward_components=event['reward_components'],
                    terminal=terminal,truncated=truncated,thinking=event['thinking'],
                    generation_truncated=event['generation_truncated'],policy_version=update)
        if truncated:sample['timeout_value']=ppo.input_value(model,head,b.prepare(tokenizer,cfg)['ids'])
        samples.append(sample)
    return samples


def diagnostic(model,head,tokenizer,generation,branches,cfg,deadline,log,args):
    entry.gpu_smoke(model,tokenizer,generation,branches,cfg,deadline,log)
    clone=copy.deepcopy(branches[0]);clone.generator=torch.Generator(device='cuda').manual_seed(99)
    clone.episode.hints.active=dict(reference_index=0,text='diagnostic',kind='diagnostic')
    clone.episode.hints.remaining=10
    prepared=clone.prepare(tokenizer,cfg)
    decoded,response=batch.generate_batch(model,tokenizer,generation,[prepared],deadline=deadline)[0]
    ids=torch.tensor([prepared['ids']+response],device='cuda')
    with torch.no_grad():
        old,value=ppo.policy_stats(model,head,ids,len(response))
        with model.disable_adapter():ref,_=ppo.policy_stats(model,head,ids,len(response),with_value=False)
    if not args.resume and float((old-ref).abs().max())>1e-5:raise AssertionError('새 LoRA의 초기정책이 원본과 다릅니다')
    model.train();new,v=ppo.policy_stats(model,head,ids,len(response))
    mismatch=float((old-new.detach()).abs().max())
    if mismatch>.02:raise AssertionError(f'수집/학습 확률 불일치 {mismatch}')
    sample=dict(old_log_probs=old,old_value=float(value),advantage=1.,**{'return':float(value)+.1})
    loss,_=ppo.loss_for_turn(new,v,sample,args);loss.backward()
    norm=torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad]+list(head.parameters()),1.,error_if_nonfinite=True)
    model.zero_grad(set_to_none=True);head.zero_grad(set_to_none=True);model.eval()
    log('thinking_gradient_smoke',synthetic_hint=True,environment_actions=0,optimizer_steps=0,
        thinking=prepared['selected'].thinking,response_tokens=len(response),max_new_tokens=prepared['selected'].max_new_tokens,
        recompute_max_logprob_error=mismatch,grad_norm=float(norm),generation_truncated=decoded['generation_truncated'])


def train(model,head,optimizer,tokenizer,generation,branches,cfg,args,root,manifest,runtime,log,began):
    target=runtime['update']+args.updates;safe=True;reason='error';latest=None
    deadline=began+args.hard_minutes*60;soft=began+args.soft_minutes*60
    sizing=entry.BatchSizing(maximum=len(branches));sizing.caps=runtime.get('caps',sizing.caps)
    saved_at=time.monotonic();saved_turns=runtime['total_turns']
    def save():
        nonlocal latest,saved_at,saved_turns
        runtime['caps']=sizing.caps;runtime['fingerprints']=fingerprints(branches,tokenizer,cfg)
        latest=ppo.save_training(root,model,head,optimizer,branches,manifest,runtime)
        log('checkpoint',path=str(latest),update=runtime['update'],phase=runtime['phase'],collected=len(runtime['samples']))
        saved_at=time.monotonic();saved_turns=runtime['total_turns']
    save()
    try:
        while runtime['update']<target:
            if time.monotonic()>=soft:reason='soft_time_limit';break
            counts=Counter(s['branch_id'] for s in runtime['samples'])
            if not all(counts[b.id]==args.rounds for b in branches):
                reset_finished(branches,cfg,log)
                groups={False:[],True:[]}
                for b in branches:
                    if counts[b.id]<args.rounds:
                        p=b.prepare(tokenizer,cfg);groups[p['selected'].thinking].append(p)
                for thinking,pending in groups.items():
                    pending.sort(key=lambda p:len(p['ids']))
                    while pending:
                        if time.monotonic()>=soft:raise TimeoutError('수집 시간 제한')
                        selected=pending[:sizing.caps[thinking]];safe=False
                        tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
                        result=consume_batch(model,head,tokenizer,generation,selected,cfg,runtime['update'],deadline,log)
                        if result is None:
                            safe=True;sizing.oom(thinking,len(selected));torch.cuda.empty_cache();continue
                        runtime['samples'].extend(result);runtime['total_turns']+=len(result);safe=True
                        del pending[:len(selected)]
                        sizing.observe(thinking,len(selected),entry.memory_stats())
                        log('collection_batch',update=runtime['update'],size=len(result),thinking=thinking,
                            seconds=time.monotonic()-tick,collected=len(runtime['samples']),total_turns=runtime['total_turns'])
                        print(f"collect update={runtime['update']} count={len(runtime['samples'])}/{args.rounds*len(branches)} total={runtime['total_turns']}",flush=True)
                        if runtime['total_turns']-saved_turns>=64 or time.monotonic()-saved_at>=300:save()
                continue
            boots={b.id:0. if b.steps and b.steps[-1]['actual_escape'] else ppo.input_value(model,head,b.prepare(tokenizer,cfg)['ids']) for b in branches}
            advstats=ppo.advantages(runtime['samples'],boots,args)
            runtime['phase']='ready';save()
            if time.monotonic()>=soft:reason='soft_time_limit';break
            safe=False
            stats=ppo.update_policy(model,head,optimizer,runtime['samples'],args,log,runtime['update'],deadline=deadline)
            safe=True
            samples=runtime['samples'];components=Counter()
            for s in samples:components.update(s['reward_components'])
            log('update',update=runtime['update'],**advstats,**stats,
                samples_by_game=dict(Counter(s['game'] for s in samples)),
                task_reward=sum(s['reward'] for s in samples),reward_components=dict(components),
                on_turns=sum(s['thinking'] for s in samples),
                on_tokens=sum(len(s['old_log_probs']) for s in samples if s['thinking']),
                off_tokens=sum(len(s['old_log_probs']) for s in samples if not s['thinking']),
                total_turns=runtime['total_turns'],reference_kl=sum(s['reference_kl'] for s in samples)/len(samples))
            torch.save(samples,root/f"rollout_{runtime['update']:04d}.pt")
            if args.smoke and (not stats['optimizer_steps'] or stats['adapter_delta_l2']<=0):raise AssertionError('실제 LoRA 업데이트 없음')
            runtime['update']+=1;runtime['samples']=[];runtime['phase']='collect';save()
            print('update completed',runtime['update'],stats,flush=True)
        else:reason='completed'
    except (TimeoutError,batch.GenerationDeadline):reason='time_limit'
    except KeyboardInterrupt:reason='interrupted'
    except Exception as error:log('error',error_type=type(error).__name__,message=str(error));raise
    finally:
        if safe and reason!='error':save()
        report=dict(reason=reason,completed_updates=runtime['update'],total_train_turns=runtime['total_turns'],
                    pending_samples=len(runtime['samples']),latest_checkpoint=str(latest),safe_boundary=safe,
                    elapsed_seconds=time.monotonic()-began,train_games=list(ppo.TRAIN_GAMES),test_game_used=False)
        (root/'summary.json').write_text(json.dumps(report,indent=2));log('end',**report)
    return report


def main(argv=None):
    began=time.monotonic();args=parse_args(argv)
    if not args.check and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):raise ValueError('GPU 실행은 Slurm에서만 가능합니다')
    torch.set_num_threads(2 if args.check else 4);torch.manual_seed(args.seed);random.seed(args.seed)
    baseline=json.loads((BASELINE/'manifest.json').read_text());ppo.state_io.verify_sources(baseline)
    if not json.loads((BASELINE/'summary.json').read_text())['reason']=='completed':raise ValueError('완료된 Baseline이 필요합니다')
    root=args.log_dir/(base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]);root.mkdir(parents=True)
    print('Multienv PPO:',root,flush=True)
    cfg=base.settings(args.episode_turns,0)
    tokenizer=base.AutoTokenizer.from_pretrained(base.goal.verified_snapshot(),local_files_only=True)
    with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):branches=entry.make_branches(ppo.TRAIN_GAMES,args.train_seeds,cfg)
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    manifest=dict(training_protocol=ppo.PROTOCOL,model=base.goal.MODEL_ID,revision=base.goal.REVISION,
        training_updates=0,adapter_loaded=True,train_games=list(ppo.TRAIN_GAMES),test_game='game3-2-easy',
        policy_origin='fresh_lora_on_original_9b; no032',settings=settings,agent_settings=vars(cfg),
        instruction_by_mode=baseline['instruction_by_mode'],baseline_run=str(BASELINE),
        baseline_manifest_sha256=ppo.state_io.sha(BASELINE/'manifest.json'),compute_dtype='float32',
        source_sha256=archive(root),packages=base.runner.package_versions(),slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        loss='environment_turn_GAE; token_mean_per_action; equal_action_minibatch_mean',
        reward='baseline_environment_reward + separate mean_sampled_reference_KL_cost',
        evaluation='separate frozen evaluation; no test-driven checkpoint selection')
    restored=None
    if args.resume:
        restored=ppo.read_training(args.resume);path,old,env,state=restored
        ignored={'check','updates','resume','soft_minutes','hard_minutes','log_dir'}
        for k,v in settings.items():
            if k not in ignored and old['settings'][k]!=v:raise ValueError('재개 설정 불일치: '+k)
        manifest['policy_origin']=dict(resume=str(path),completed_updates=env['runtime']['update'])
        branches=[i['branch'] for i in env['branches']]
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    if args.check:
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            modes={str(on):[dict(game=p['branch'].game_name,tokens=len(p['ids']),thinking=p['selected'].thinking) for p in entry.smoke_inputs(branches,tokenizer,cfg,on)] for on in (False,True)}
        (root/'preflight.json').write_text(json.dumps(dict(passed=True,model_weights_loaded=False,gpu_used=False,modes=modes),indent=2))
        print('CPU preflight passed');return
    model,audit=base.runner.load_text_model(base.goal.verified_snapshot());model.float()
    model,targets=lora.attach_lora(model,args.lora_rank)
    head=nn.Linear(model.config.hidden_size,1).to('cuda',dtype=torch.float32);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
    optimizer=torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.requires_grad],lr=args.learning_rate),dict(params=head.parameters(),lr=args.value_learning_rate)],eps=1e-5,weight_decay=0.)
    runtime=dict(update=0,total_turns=0,samples=[],phase='collect')
    if restored:
        branches=ppo.restore_training(path,model,head,optimizer,env,state,'cuda');runtime=env['runtime']
        with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink):
            if fingerprints(branches,tokenizer,cfg)!=runtime['fingerprints']:raise AssertionError('복원 다음 입력/상태 불일치')
    else:
        for b in branches:b.generator=torch.Generator(device='cuda').manual_seed(b.generator_seed)
    generation=base.runner.make_generation_config(tokenizer,model,dict(max_new_tokens=4192,do_sample=False,top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
    model.eval();head.eval()
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    previous=signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(event=event,timestamp_kst=base.runner.now(),**fields),ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        log('start',**manifest)
        try:
            log('model_ready',lora_target_count=len(targets),trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),optimizer_state_count=len(optimizer.state),restored=bool(restored))
            if args.smoke:diagnostic(model,head,tokenizer,generation,branches,cfg,began+args.hard_minutes*60,log,args)
            train(model,head,optimizer,tokenizer,generation,branches,cfg,args,root,manifest,runtime,log,began)
        finally:signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':main()
