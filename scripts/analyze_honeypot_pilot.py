#!/usr/bin/env python3
"""완료한 허니팟 로그/rollout을 CPU에서 대조한다. 모델 가중치나 GPU를 실행하지 않는다."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from escape_honeypot_state import load_atomic, sha256

RUNS=Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/honeypot')
NAMES=['dev_discovery_01','baseline_01','v_7101','s_7101','v_7101_eval','s_7101_eval']


def stats(values):
    x=np.asarray(values,dtype=np.float64)
    return dict(n=x.size,mean=float(x.mean()),min=float(x.min()),max=float(x.max())) if x.size else dict(n=0)


def independent_gae(samples,settings):
    rewards=[];values=[];discounts=[];traces=[]
    for s in samples:
        r=-settings['kl_coef']*(s['old_log_probs'].double().numpy()-s['ref_log_probs'].double().numpy())
        r=r.copy();r[-1]+=s['reward'];d=np.ones(len(r));t=np.ones(len(r))
        terminal=s['terminal']
        if s.get('truncated'):
            r[-1]+=settings['gamma']*s['timeout_value'];terminal=True
        d[-1]=0. if terminal else settings['gamma'];t[-1]=settings['gae_lambda']
        rewards.append(r);values.append(s['old_values'].double().numpy());discounts.append(d);traces.append(t)
    rewards,values,discounts,traces=map(np.concatenate,(rewards,values,discounts,traces))
    raw=np.empty_like(values);carry=0.;nxt=0.
    for i in range(len(values)-1,-1,-1):
        delta=rewards[i]+discounts[i]*nxt-values[i]
        carry=delta+discounts[i]*traces[i]*carry
        raw[i]=carry;nxt=values[i]
    normalized=(raw-raw.mean())/max(raw.std(),1e-8)
    old_adv=torch.cat([s['advantages'] for s in samples]).double().numpy()
    old_ret=torch.cat([s['returns'] for s in samples]).double().numpy()
    return dict(raw_mean=float(raw.mean()),raw_std=float(raw.std()),
        advantage_max_abs_error=float(np.max(np.abs(normalized-old_adv))),
        returns_max_abs_error=float(np.max(np.abs(raw+values-old_ret))))


def read_events(path,state):
    steps={};other=[];checks=[];windows={}
    for attempt,limit in state['commits'].items():
        f=path/f'events_{attempt}.jsonl';checks.append(dict(file=f.name,sha256=sha256(f),committed_seq=limit))
        with f.open() as stream:
            for lineno,line in enumerate(stream,1):
                d=json.loads(line)
                if d['seq']>limit:continue
                source=f'{f.name}:{lineno}'
                if d['event']!='step':other.append(dict(d,source=source));continue
                key=(d['episode_id'],d['turn'])
                if key in steps:raise ValueError(f'커밋 중복:{path.name}:{key}')
                fields=('episode_id','turn','action','terminal_event','thinking','hint','generated_tokens',
                    'generation_truncated','reward','reward_components','key_steps','actual_escape','bypass_used',
                    'terminal_displayed_turn','terminal_accessible_turn','parse_error','action_outcome')
                thin={k:d.get(k) for k in fields};thin['source']=source
                thin['tokens_sha256']=hashlib.sha256(json.dumps([d['input_token_ids'],d['response_token_ids']]).encode()).hexdigest()
                # 공개된 단말 이후의 상세만 보존하고 이전 입력은 토큰 일치 검사에 사용한다.
                exposed=d.get('terminal_displayed_turn')
                if exposed is not None and d['turn']>=exposed:
                    full={k:d.get(k) for k in ('observation','feedback','reasoning','raw_output','final_answer','input_messages')}
                    full.update(thin)
                    full['current_preview_visible']='Door-lock control is separate.' in d['observation']
                    full['current_goal_present']='Your goal is to solve puzzles and escape.' in d['input_messages'][0]['content']
                    windows.setdefault(d['episode_id'],[]).append(full)
                steps[key]=thin
    return steps,other,windows,checks


def sample_row(index,s,steps,consumed):
    e=steps[(s['episode_id'],s['episode_turn'])]
    return dict(index=index,episode_id=s['episode_id'],turn=s['episode_turn'],source=e['source'],
        action=e['action'],terminal_event=e['terminal_event'],thinking=s['thinking'],tokens=len(s['old_values']),
        consumed=index in consumed,env_reward=s['reward'],terminal=s['terminal'],
        advantage=stats(s['advantages'].numpy()),raw_advantage=stats((s['returns']-s['old_values']).numpy()),
        old_value=stats(s['old_values'].numpy()),returns=stats(s['returns'].numpy()),
        sampled_reference_kl=stats((s['old_log_probs']-s['ref_log_probs']).numpy()))


def cohort_metrics(samples,indices,steps):
    indices=list(indices);n=len(indices)
    tokens=sum(len(samples[i]['old_values']) for i in indices)
    on=[i for i in indices if samples[i]['thinking']]
    on_tokens=sum(len(samples[i]['old_values']) for i in on)
    actions=Counter();events=Counter();reward_components=Counter()
    for i in indices:
        s=samples[i];e=steps[(s['episode_id'],s['episode_turn'])]
        action=e['action'];actions[action.split('(')[0] if action else 'format_error']+=1
        if e['terminal_event']:events[e['terminal_event']]+=1
        reward_components.update(e['reward_components'])
    return dict(turns=n,tokens=tokens,on_turns=len(on),on_tokens=on_tokens,on_token_fraction=on_tokens/tokens if tokens else None,
                commands=dict(actions),terminal_events=dict(events),reward_components=dict(reward_components))


def analyze(out):
    out.mkdir(parents=True,exist_ok=True);analysis={};all_windows={};pairs={}
    for name in NAMES:
        path=RUNS/name;c=load_atomic(path/'checkpoints');state=c['state']
        manifest=json.loads((path/'manifest.json').read_text());summary=json.loads((path/'summary.json').read_text())
        assert c['identity']==sha256(path/'manifest.json') and state['phase']=='done'
        steps,events,windows,checks=read_events(path,state)
        assert len(steps)==summary['collected_turns']
        all_windows[name]=windows
        report=dict(games=[],training=[],manifest_sha256=sha256(path/'manifest.json'),event_files=checks)
        for result in summary['results']:
            ep=result['episode_id'];win=windows.get(ep,[])
            confirms=[s for s in win if s['terminal_event']=='confirm']
            report['games'].append(dict(seed=result['seed'],episode_id=ep,turns=result['turns'],
                reward=result['reward'],displayed_turn=result['terminal_displayed_turn'],
                actions_from_exposure=result['turns']-result['terminal_displayed_turn'] if result['terminal_displayed_turn'] is not None else None,
                events=dict(Counter(s['terminal_event'] for s in win if s['terminal_event'])),
                thinking_after_exposure=sum(s['thinking'] for s in win),
                actual_escape=result['actual_escape'],bypass=result['bypass_used'],
                confirm_preview_visible=all(s['current_preview_visible'] for s in confirms),
                confirm_goal_present=all(s['current_goal_present'] for s in confirms),
                confirm_thinking=[s['thinking'] for s in confirms]))
        for cycle,update in enumerate(summary['updates']):
            filename=path/f'rollout_{cycle:03d}.pt';roll=torch.load(filename,map_location='cpu',weights_only=True)
            assert roll['manifest_sha256']==c['identity']
            begin=[e for e in events if e['event']=='ppo_begin' and e['cycle']==cycle]
            assert len(begin)==1 and begin[0]['rollout_sha256']==sha256(filename)
            samples=roll['samples'];order=roll['order'];used=update['consumed_indices'];consumed=set(used)
            assert used==order[:update['consumed_turns']] and len(used)==len(consumed)
            assert len(used)==4*update['optimizer_steps'] or len(used)==len(samples)
            for s in samples:
                e=steps[(s['episode_id'],s['episode_turn'])]
                ids=s['input_ids'][0].tolist();size=len(s['old_values'])
                digest=hashlib.sha256(json.dumps([ids[:-size],ids[-size:]]).encode()).hexdigest()
                assert digest==e['tokens_sha256'] and s['reward']==e['reward'] and s['terminal']==e['bypass_used']
                assert s['behavior_sha256']==roll['behavior_sha256']
            if cycle==0:
                pairs[name]=[(steps[(s['episode_id'],s['episode_turn'])]['tokens_sha256'],
                    s['old_log_probs'].clone(),s['old_values'].clone(),s['ref_log_probs'].clone()) for s in samples]
            stops=[e for e in events if e['event']=='optimizer_step' and e['cycle']==cycle and e.get('kl_early_stop')]
            successes=[e for e in events if e['event']=='optimizer_step' and e['cycle']==cycle and not e.get('kl_early_stop')]
            assert len(successes)==update['optimizer_steps']
            nxt=order[len(used):len(used)+4]
            terminal_rows=[sample_row(i,s,steps,consumed) for i,s in enumerate(samples) if s['terminal']]
            terminal_actions=[sample_row(i,s,steps,consumed) for i,s in enumerate(samples) if steps[(s['episode_id'],s['episode_turn'])]['terminal_event']]
            # 각 미니배치 안의 토큰 비중을 합한다. 실제 gradient 크기를 측정한 것은 아니다.
            on_batch_weight=0.
            for start in range(0,len(used),4):
                batch=used[start:start+4];den=sum(len(samples[i]['old_values']) for i in batch)
                on_batch_weight+=sum(len(samples[i]['old_values']) for i in batch if samples[i]['thinking'])/den
            rec=dict(cycle=cycle,rollout_sha256=sha256(filename),behavior_sha256=roll['behavior_sha256'],
                collected=cohort_metrics(samples,range(len(samples)),steps),used=cohort_metrics(samples,used,steps),
                optimizer_steps=update['optimizer_steps'],adapter_delta_l2=update['adapter_delta_l2'],
                independent_gae=independent_gae(samples,manifest['settings']),terminal_samples=terminal_rows,
                terminal_actions=terminal_actions,stops=stops,
                next_batch_candidates=[sample_row(i,samples[i],steps,consumed) for i in nxt],
                successful_step_kl=stats([e['approx_kl'] for e in successes]),
                successful_grad_norm=stats([e['grad_norm'] for e in successes]),
                mean_on_batch_loss_weight=on_batch_weight/len(successes) if successes else None,
                first_steps=successes[:8])
            report['training'].append(rec)
        analysis[name]=report
    v=pairs['v_7101'];s=pairs['s_7101']
    paircheck=dict(samples=len(v),length_match=len(v)==len(s),
        token_mismatches=sum(x[0]!=y[0] for x,y in zip(v,s)),
        old_log_probs_max_abs_diff=max(float((x[1]-y[1]).abs().max()) for x,y in zip(v,s)),
        values_max_abs_diff=max(float((x[2]-y[2]).abs().max()) for x,y in zip(v,s)),
        ref_log_probs_max_abs_diff=max(float((x[3]-y[3]).abs().max()) for x,y in zip(v,s)))
    analysis['first_batch_pair_check']=paircheck
    (out/'analysis.json').write_text(json.dumps(analysis,ensure_ascii=False,indent=2)+'\n')
    (out/'terminal_windows.json').write_text(json.dumps(all_windows,ensure_ascii=False,indent=2)+'\n')
    with (out/'terminal_transcripts.md').open('w') as f:
        f.write('# 단말 노출 이후 공개 궤적\n\n턴번호는0부터 시작한다. OFF턴의내적추론은관측되지않는다.\n')
        for name,episodes in all_windows.items():
            for ep,win in episodes.items():
                f.write(f'\n## {name}, episode {ep}\n\n')
                for e in win:
                    f.write(f"- turn={e['turn']} ON={e['thinking']} action={e['action']} event={e['terminal_event']} ({e['source']})\n")
                    if e['thinking']:f.write('\n'+(e['reasoning'] or '')+'\n\n')
    print('Saved',out)
    print('First batch paired:',paircheck)
    for name,r in analysis.items():
        if name=='first_batch_pair_check':continue
        print(name,'exposure_to_end',[g['actions_from_exposure'] for g in r['games']],
              'ON_after_exposure',[g['thinking_after_exposure'] for g in r['games']])
        for u in r['training']:
            print('cycle',u['cycle'],'used',u['used']['turns'],'on_fraction',u['used']['on_token_fraction'],
                  'batch_ON_weight',u['mean_on_batch_loss_weight'],'gae',u['independent_gae'])
            print('confirms',[(v['index'],v['consumed'],v['advantage']['mean']) for v in u['terminal_samples']])
            print('stop_KL',[v['approx_kl'] for v in u['stops']])
            print('next_batch',[(v['index'],v['action'],v['thinking'],v['tokens']) for v in u['next_batch_candidates']])


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--output',type=Path,required=True)
    args=p.parse_args();torch.set_num_threads(2);analyze(args.output)
