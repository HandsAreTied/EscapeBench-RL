"""Summarize and cross-check the bundled evaluation trajectories using only Python."""
import argparse
from collections import defaultdict
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import statistics as st

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'baseline': 'Baseline', 'ppo': 'PPO', 'sft': 'SFT', 'gail': 'SFT+GAIL-PPO'}


def summarize():
    replay_root = ROOT/'results/replays'
    manifest = json.loads((replay_root/'manifest.json').read_text())
    audit_root = ROOT/'results/policy_metrics'
    audit = json.loads((audit_root/'validation.json').read_text())
    for source in manifest['source_events']:
        if source['sha256'] != audit[NAMES[source['method']]]['events_sha256']:
            raise ValueError('Replay and original analysis refer to different events.')
    for game, digest in audit['yaml_sha256'].items():
        if manifest['environment_files_sha256'][f'data/{game}.yaml'] != digest:
            raise ValueError('Environment denominator source mismatch.')
    with (audit_root/'episodes.csv').open() as stream:
        previous = {(r['policy'],r['game'],int(r['seed'])): r for r in csv.DictReader(stream)}
    episodes = []
    for entry in manifest['trajectories']:
        path = replay_root/entry['file']
        if hashlib.sha256(path.read_bytes()).hexdigest() != entry['sha256']:
            raise ValueError(f'Trajectory checksum mismatch: {path.name}')
        with gzip.open(path,'rt',encoding='utf-8') as stream:
            rows = [json.loads(line) for line in stream]
        if len(rows) != entry['steps'] or [r['turn'] for r in rows] != list(range(len(rows))):
            raise ValueError('Missing, duplicated or reordered turns.')
        keys_total, tools_total = audit['totals'][entry['game']]
        keys = tools = hint_count = 0
        early = None
        prior_hint = None
        for row in rows:
            hint = row['hint']
            if hint and early is None:
                early = 100*(keys+tools)/(keys_total+tools_total)
            # In these runs hints remain visible for up to 10 turns, then expire.
            # A repeated hint after expiry counts as a new exposure.
            if hint and not prior_hint:
                hint_count += 1
            elif hint and prior_hint and hint != prior_hint:
                raise ValueError('Unexpected overlapping hint transition; inspect original exposure flags.')
            prior_hint = hint
            if row['key_steps']-keys != row['key_steps_delta'] or row['tools_collected']-tools != row['tools_collected_delta']:
                raise ValueError('Progress delta mismatch.')
            keys, tools = row['key_steps'], row['tools_collected']
            if not 0 <= keys <= keys_total or not 0 <= tools <= tools_total:
                raise ValueError('Progress outside environment totals.')
        progress = 100*(keys+tools)/(keys_total+tools_total)
        result = dict(policy=NAMES[entry['method']],game=entry['game'],seed=entry['seed'],
                      total_steps=len(rows),actual_escape=rows[-1]['actual_escape'],key_steps=keys,
                      total_key_steps=keys_total,tools_collected=tools,total_tools=tools_total,
                      progress_pct=progress,early_exit_progress_pct=early if early is not None else progress,
                      hints_used=hint_count)
        reference = previous[(result['policy'],result['game'],result['seed'])]
        for field in ('total_steps','key_steps','total_key_steps','tools_collected','total_tools','early_exit_progress_pct','hints_used'):
            if not math.isclose(result[field],float(reference[field]),abs_tol=1e-8):
                raise ValueError(f'Original analysis mismatch: {entry["file"]} {field}')
        if result['actual_escape'] != (reference['actual_escape']=='True'):
            raise ValueError('Original escape result mismatch.')
        episodes.append(result)
    if len(episodes)!=48 or len(previous)!=48:
        raise ValueError('Expected 48 complete evaluation trajectories.')
    groups=defaultdict(list)
    for row in episodes:groups[(row['game'],row['policy'])].append(row)
    aggregated=[]
    for game in sorted(audit['totals']):
        for policy in NAMES.values():
            rows=groups[(game,policy)]
            if sorted(r['seed'] for r in rows)!=[1601,1602,1603,1604]:
                raise ValueError('Expected four distinct evaluation seeds.')
            item=dict(game=game,policy=policy,n=len(rows),escaped=sum(r['actual_escape'] for r in rows),
                      total_key_steps=rows[0]['total_key_steps'],total_tools=rows[0]['total_tools'])
            for field in ('key_steps','tools_collected','progress_pct','early_exit_progress_pct','hints_used','total_steps'):
                values=[r[field] for r in rows]
                item[field]=dict(mean=st.mean(values),sample_sd=st.stdev(values))
            aggregated.append(item)
    return dict(verified_trajectories=len(episodes),verified_actions=sum(r['total_steps'] for r in episodes),
                aggregates=aggregated,episodes=episodes)


def markdown(data):
    lines=['| 환경 | 방법 | 탈출 | Key Steps | Tools Collected | Progress (%) |',
           '|---|---|---:|---:|---:|---:|']
    for r in data['aggregates']:
        lines.append(f"| {r['game'][4:-5]} | {r['policy']} | {r['escaped']}/{r['n']} | "
                     f"{r['key_steps']['mean']:.2f}/{r['total_key_steps']} | "
                     f"{r['tools_collected']['mean']:.2f}/{r['total_tools']} | "
                     f"{r['progress_pct']['mean']:.2f} ± {r['progress_pct']['sample_sd']:.2f} |")
    lines += ['', '| 환경 | 방법 | Hints Used | Total Steps | Early Exit Progress (%) |',
              '|---|---|---:|---:|---:|']
    for r in data['aggregates']:
        lines.append(f"| {r['game'][4:-5]} | {r['policy']} | {r['hints_used']['mean']:.2f} | "
                     f"{r['total_steps']['mean']:.2f} | {r['early_exit_progress_pct']['mean']:.2f} |")
    return '\n'.join(lines)


if __name__ == '__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--format',choices=('markdown','json'),default='markdown')
    args=parser.parse_args()
    data=summarize()
    print(json.dumps(data,ensure_ascii=False,indent=2) if args.format=='json' else markdown(data))
