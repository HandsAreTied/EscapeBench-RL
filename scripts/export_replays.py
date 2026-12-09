"""Export compact, auditable trajectories from completed evaluation events."""
import argparse
from contextlib import ExitStack
import gzip
import json
from pathlib import Path

from replay_cpu import ROOT, TERMINALS, environment_hashes, sha256

FIELDS = ('turn', 'observation', 'action', 'executed_action', 'feedback', 'hint',
          'plan_after', 'scene_before', 'scene_after', 'key_steps', 'tools_collected',
          'key_steps_delta', 'tools_collected_delta', 'actual_escape')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--source', action='append', required=True, metavar='METHOD=EVENTS_JSONL')
    parser.add_argument('--engine', type=Path, default=ROOT/'EscapeBench')
    parser.add_argument('--output', type=Path, default=ROOT/'results/replays')
    args = parser.parse_args()
    args.output.mkdir(parents=True, exist_ok=True)
    manifest = dict(schema_version=1, environment_files_sha256=environment_hashes(args.engine),
                    source_events=[], trajectories=[])
    methods = set()
    for spec in args.source:
        method, filename = spec.split('=', 1)
        if method not in ('baseline', 'ppo', 'sft', 'gail') or method in methods:
            raise ValueError('Specify each of baseline, ppo, sft, gail at most once.')
        methods.add(method)
        source = Path(filename)
        records = {}
        with ExitStack() as stack:
            streams = {}
            for line in source.open(encoding='utf-8'):
                row = json.loads(line)
                if row.get('event') != 'step':
                    continue
                game, seed = row['game'], row['seed']
                if game not in TERMINALS or seed not in (1601, 1602, 1603, 1604):
                    raise ValueError('Unexpected evaluation game or seed.')
                key = (game, seed)
                if key not in records:
                    name = f'{method}_{game}_{seed}.jsonl.gz'
                    records[key] = dict(method=method, game=game, seed=seed, file=name, steps=0)
                    raw = stack.enter_context((args.output/name).open('wb'))
                    streams[key] = stack.enter_context(gzip.GzipFile(filename='', fileobj=raw, mode='wb', mtime=0))
                entry = records[key]
                if row['turn'] != entry['steps'] or entry.get('actual_escape'):
                    raise ValueError('Noncontiguous or restarted trajectory.')
                streams[key].write((json.dumps({field: row[field] for field in FIELDS}, ensure_ascii=False)+'\n').encode())
                entry.update(steps=entry['steps']+1, actual_escape=row['actual_escape'], final_key_steps=row['key_steps'])
        if len(records) != 12:
            raise ValueError('Expected 3 games x 4 seeds per evaluation.')
        for entry in records.values():
            if not entry['actual_escape'] and entry['steps'] != 2048:
                raise ValueError('Incomplete evaluation trajectory.')
            entry['sha256'] = sha256(args.output/entry['file'])
            manifest['trajectories'].append(entry)
        manifest['source_events'].append(dict(method=method, run=source.parent.name, sha256=sha256(source)))
    manifest['trajectories'].sort(key=lambda r:(r['method'],r['game'],r['seed']))
    (args.output/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2)+'\n')
    print(f"Exported {len(manifest['trajectories'])} complete trajectories to {args.output}")


if __name__ == '__main__':
    main()
