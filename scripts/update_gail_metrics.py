"""Validate a completed GAIL evaluation against Baseline and merge its metrics."""
import argparse
import csv
import importlib.util
import json
from pathlib import Path

ROOT=Path(__file__).resolve().parents[1]


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--run',type=Path,required=True)
    parser.add_argument('--baseline-run',type=Path,required=True)
    args=parser.parse_args()
    source=ROOT/'src/analyze_escape_policy_metrics.py'
    spec=importlib.util.spec_from_file_location('metrics',source)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    out=ROOT/'results/policy_metrics'
    audit=json.loads((out/'validation.json').read_text())
    expected=json.loads((args.baseline_run/'manifest.json').read_text())
    if module.file_hash(args.baseline_run/'manifest.json')!=audit['Baseline']['manifest_sha256']:
        raise ValueError('Baseline manifest differs from recorded analysis.')
    new, _, evidence=module.read_run(args.run,'SFT+GAIL-PPO',audit['totals'],expected)
    assert len(new)==12
    if json.loads((args.run/'summary.json').read_text())['training_updates']!=0:
        raise ValueError('Evaluation updated model weights.')
    rows=[r for r in json.loads((out/'metrics.json').read_text()) if r['policy']!='SFT+GAIL-PPO']+new
    assert len(rows)==48
    module.dump(out/'metrics.json',rows)
    episodes=[];intervals=[]
    for r in rows:
        e={k:v for k,v in r.items() if not isinstance(v,(list,dict))}
        for kind in ('format_error','target_error','no_effect'):e[kind]=r['outcomes'].get(kind,0)
        episodes.append(e)
        intervals.extend({k:r[k] for k in ('policy','game','seed')}|x for x in r['intervals'])
    for name,records in [('episodes.csv',episodes),('intervals.csv',intervals)]:
        with (out/name).open('w',newline='') as stream:
            writer=csv.DictWriter(stream,fieldnames=list(records[0]),lineterminator='\n')
            writer.writeheader();writer.writerows(records)
    audit['SFT+GAIL-PPO']=evidence
    audit['validated_trajectories']=len(rows)
    audit['validated_actions']=sum(r['total_steps'] for r in rows)
    audit['gail_condition_comparison']='games, seeds, turns, settings, instructions, model, revision equal to Baseline'
    audit['gail_update_script_sha256']=module.file_hash(Path(__file__))
    module.dump(out/'validation.json',audit)
    print('Verified and merged:',len(rows),'trajectories,',audit['validated_actions'],'actions')


if __name__=='__main__':main()
