"""환경 행동 단위 GAE/동일 가중 PPO와 원자적 다환경 학습 재개."""
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import uuid
import time
from collections import defaultdict

import torch
from peft import set_peft_model_state_dict
from safetensors.torch import load_file
from ppo_core import sampled_log_probs
import escape_batch_resume as state_io

entry=state_io.entry
TRAIN_GAMES=('game1-1-easy','game2-1-easy')
PROTOCOL='multienv_turn_ppo_v1'


def validate_games(games):
    if tuple(games)!=TRAIN_GAMES:raise ValueError('학습은 1-1/2-1만 허용합니다. 3-2는 평가용입니다')


def policy_stats(model,head,ids,response_length,temperature=.7,with_value=True):
    out=model(input_ids=ids,attention_mask=torch.ones_like(ids),use_cache=False,
              output_hidden_states=with_value,logits_to_keep=response_length+1,return_dict=True)
    logp=sampled_log_probs(out.logits[0,:-1],ids[0,-response_length:],temperature)
    value=head(out.hidden_states[-1][0,-response_length-1].float()).squeeze() if with_value else None
    return logp,value


def input_value(model,head,ids):
    device=next(model.parameters()).device
    with torch.no_grad():
        x=torch.tensor([ids],device=device)
        out=model(input_ids=x,attention_mask=torch.ones_like(x),use_cache=False,
                  output_hidden_states=True,logits_to_keep=1,return_dict=True)
        return float(head(out.hidden_states[-1][0,-1].float()).squeeze())


def advantages(samples,bootstraps,args):
    groups=defaultdict(list)
    for s in samples:
        if s['game'] not in TRAIN_GAMES:raise ValueError('평가 환경 샘플 혼입')
        groups[s['branch_id']].append(s)
    raw=[]
    for key,rows in groups.items():
        carry=0.;next_value=bootstraps[key]
        for i in range(len(rows)-1,-1,-1):
            s=rows[i]
            if s['terminal'] and s['truncated']:raise ValueError('종료/시간제한 동시 지정')
            if i+1<len(rows) and not(s['terminal'] or s['truncated']):
                if rows[i+1]['episode_id']!=s['episode_id'] or rows[i+1]['turn']!=s['turn']+1:
                    raise ValueError('에피소드/턴 연결 불일치')
            if s['terminal']:next_value=0.;carry=0.
            elif s['truncated']:next_value=s['timeout_value'];carry=0.
            kl=float((s['old_log_probs']-s['ref_log_probs']).mean())
            s['reference_kl']=kl
            s['learning_reward']=s['reward']-args.kl_coef*kl
            delta=s['learning_reward']+args.gamma*next_value-s['old_value']
            carry=delta+args.gamma*args.gae_lambda*carry
            s['raw_advantage']=carry;s['return']=carry+s['old_value']
            raw.append(carry);next_value=s['old_value']
    values=torch.tensor(raw,dtype=torch.float64)
    std=float(values.std(unbiased=False));mean=float(values.mean())
    for s in samples:s['advantage']=(s['raw_advantage']-mean)/max(std,1e-8)
    return dict(advantage_mean=mean,advantage_std=std)


def loss_for_turn(logp,value,s,args):
    old=s['old_log_probs'].to(logp.device)
    ratio=(logp-old).exp();adv=s['advantage']
    policy=torch.maximum(-ratio*adv,-ratio.clamp(1-args.clip,1+args.clip)*adv).mean()
    target=torch.as_tensor(s['return'],device=value.device)
    clipped=s['old_value']+(value-s['old_value']).clamp(-args.value_clip,args.value_clip)
    critic=.5*torch.maximum((value-target).square(),(clipped-target).square())
    kl=((ratio-1)-(logp-old)).mean()
    fraction=((ratio-1).abs()>args.clip).float().mean()
    return policy+args.value_coef*critic,dict(policy_loss=policy,value_loss=critic,approx_kl=kl,clip_fraction=fraction)


def update_policy(model,head,optimizer,samples,args,log,update,deadline=float("inf")):
    device=next(model.parameters()).device
    params=[p for p in model.parameters() if p.requires_grad]+list(head.parameters())
    before={n:p.detach().cpu().clone() for n,p in model.named_parameters() if p.requires_grad}
    model.train();head.train();records=[];stop=False
    try:
        for epoch in range(args.ppo_epochs):
            order=list(range(len(samples)));random.shuffle(order)
            for start in range(0,len(order),args.minibatch_turns):
                group=[samples[i] for i in order[start:start+args.minibatch_turns]]
                optimizer.zero_grad(set_to_none=True);stats=defaultdict(float)
                for s in group:
                    if time.monotonic()>=deadline:raise TimeoutError('PPO 업데이트 시간 제한')
                    ids=s['input_ids'].to(device)
                    logp,value=policy_stats(model,head,ids,len(s['old_log_probs']))
                    loss,metrics=loss_for_turn(logp,value,s,args)
                    if not torch.isfinite(loss):raise FloatingPointError('PPO loss가 유한하지 않습니다')
                    (loss/len(group)).backward()
                    for k,v in metrics.items():stats[k]+=float(v.detach())/len(group)
                    del ids,logp,value,loss,metrics
                # 단일 긴 추론 샘플이 아닌 행동 평균 KL로 minibatch 전체를 검사한다.
                if stats['approx_kl']>args.target_kl:
                    optimizer.zero_grad(set_to_none=True);stop=True
                    log('kl_early_stop',update=update,epoch=epoch,**stats);break
                norm=torch.nn.utils.clip_grad_norm_(params,args.max_grad_norm,error_if_nonfinite=True)
                optimizer.step();stats['grad_norm']=float(norm)
                records.append(dict(stats));log('optimizer_step',update=update,epoch=epoch,**stats)
            if stop:break
    finally:
        optimizer.zero_grad(set_to_none=True);model.eval();head.eval()
    delta=sum(float((p.detach().cpu()-before[n]).square().sum()) for n,p in model.named_parameters() if n in before)**.5
    targets=torch.tensor([s['return'] for s in samples]);old=torch.tensor([s['old_value'] for s in samples])
    variance=float(targets.var(unbiased=False))
    return dict(optimizer_steps=len(records),adapter_delta_l2=delta,kl_early_stop=stop,
                value_target_bias=float((old-targets).mean()),
                value_target_mse=float((old-targets).square().mean()),
                explained_variance=None if variance<1e-12 else 1-float((old-targets).var(unbiased=False))/variance,
                means={k:sum(row[k] for row in records)/len(records) for k in records[0]} if records else {})


def save_training(root,model,head,optimizer,branches,manifest,runtime):
    """モデル/価値/optimizer/環境/部分rolloutを同じ原子的フォルダで公開する。"""
    parent=Path(root)/'checkpoints';parent.mkdir(exist_ok=True,parents=True)
    name=f'update_{runtime["update"]:04d}_{runtime["phase"]}_{uuid.uuid4().hex[:8]}'
    tmp=parent/('.'+name);tmp.mkdir()
    model.save_pretrained(tmp/'adapter')
    torch.save(dict(head=head.state_dict(),optimizer=optimizer.state_dict(),torch_rng=torch.get_rng_state(),
                    cuda_rng=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    random_rng=random.getstate()),tmp/'training.pt')
    # 공통 상태 저장기는 원본동결 여부를 검증하므로 환경 전용 manifest를 명시한다.
    env_manifest=dict(manifest,training_updates=0,adapter_loaded=False)
    state_io.save_checkpoint(tmp/'environment',branches,env_manifest,dict(kind=PROTOCOL),runtime)
    (tmp/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    hashes={str(p.relative_to(tmp)):state_io.sha(p) for p in tmp.rglob('*') if p.is_file()}
    (tmp/'integrity.json').write_text(json.dumps(hashes,indent=2))
    for p in tmp.rglob('*'):
        if p.is_file():
            with p.open('rb') as stream:os.fsync(stream.fileno())
    destination=parent/name;os.replace(tmp,destination)
    latest=parent/('.LATEST_'+uuid.uuid4().hex);latest.write_text(name+'\n');os.replace(latest,parent/'LATEST')
    return destination


def read_training(path):
    path=Path(path).resolve()
    if (path/'LATEST').exists():path=path/(path/'LATEST').read_text().strip()
    for name,expected in json.loads((path/'integrity.json').read_text()).items():
        if state_io.sha(path/name)!=expected:raise ValueError('학습 checkpoint 손상: '+name)
    manifest=json.loads((path/'manifest.json').read_text())
    if manifest.get('training_protocol')!=PROTOCOL:raise ValueError('다른 학습 프로토콜/032 재개 금지')
    validate_games(manifest['train_games'])
    env=state_io.load_checkpoint(path/'environment')
    state=torch.load(path/'training.pt',map_location='cpu',weights_only=True)
    return path,manifest,env,state


def restore_training(path,model,head,optimizer,env,state,device):
    result=set_peft_model_state_dict(model,load_file(str(path/'adapter/adapter_model.safetensors')))
    if result.unexpected_keys:raise ValueError('adapter 예상 밖 키')
    head.load_state_dict(state['head']);optimizer.load_state_dict(state['optimizer'])
    branches=state_io.attach_generators(env,device=device)
    torch.set_rng_state(state['torch_rng']);random.setstate(state['random_rng'])
    if state['cuda_rng']:torch.cuda.set_rng_state_all(state['cuda_rng'])
    return branches
