"""Replay recorded evaluation actions in EscapeBench, without loading an LLM."""
import argparse
from contextlib import redirect_stdout
import gzip
import hashlib
import io
import json
from pathlib import Path
import re
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
REPLAYS = ROOT / 'results' / 'replays'
TERMINALS = {
    'game1-1-easy': ('living room', 'right door to the exit', 0),
    'game2-1-easy': ('sanctum', 'pipe', 1),
    'game3-2-easy': ('office room overview', 'ventilation pipe fence', 0),
}


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def environment_hashes(root):
    paths = sorted((root / 'src' / 'env').glob('*.py'))
    paths += [root / 'data' / f'{game}.yaml' for game in TERMINALS]
    return {path.relative_to(root).as_posix(): sha256(path) for path in paths}


def display_text(text, game):
    # Same public-name alias as the evaluated runner's fragment_one_label.
    if game == 'game2-1-easy':
        return re.sub(r'(there is |<\d+> |<applicable tool> |<interactable item> |collected a |applied )'
                      r'fragment(?=[:.\n]| to )', r'\g<1>fragment 1', text)
    return text


def require_equal(field, actual, expected, turn):
    if actual != expected:
        raise ValueError(f'Turn {turn}: {field} mismatch\nExpected: {expected!r}\nActual: {actual!r}')


def run(args):
    manifest = json.loads((REPLAYS / 'manifest.json').read_text())
    if args.list:
        print('Method    Game            Seed  Turns  Escaped')
        for entry in manifest['trajectories']:
            print(f"{entry['method']:9} {entry['game']:15} {entry['seed']:4}  {entry['steps']:5}  {entry['actual_escape']}")
        return
    entry = next((row for row in manifest['trajectories']
                  if (row['method'], row['game'], row['seed']) == (args.method, args.game, args.seed)), None)
    if entry is None:
        raise ValueError('Trajectory not found. Use --list to see available recordings.')
    engine = ROOT / 'EscapeBench'
    if not (engine / 'src/env/graph.py').exists():
        raise ValueError('Run git submodule update --init --recursive first.')
    require_equal('environment files', environment_hashes(engine), manifest['environment_files_sha256'], 'setup')
    packed = REPLAYS / entry['file']
    require_equal('trajectory SHA256', sha256(packed), entry['sha256'], 'setup')
    with gzip.open(packed, 'rt', encoding='utf-8') as stream:
        rows = [json.loads(line) for line in stream]
    require_equal('row count', len(rows), entry['steps'], 'setup')
    require_equal('turn sequence', [r['turn'] for r in rows], list(range(len(rows))), 'setup')
    if not rows or args.start_turn >= len(rows):
        raise ValueError('--start-turn must be within this trajectory.')
    sys.path.insert(0, str(engine / 'src'))
    from env.graph import Graph
    from env import global_vars as gv
    gv.reset_global_vars()
    graph = Graph(str(engine / 'data' / f'{args.game}.yaml'), use_index=True)
    shown = 0
    graph_actions = 0
    noops = 0
    print(f"{args.method} / {args.game} / seed {args.seed} / {len(rows)} recorded turns", flush=True)
    for row in rows:
        turn = row['turn']
        before_keys, before_tools = gv.count.key_steps, gv.count.tool_collected
        observation = display_text(graph.describe(), args.game)
        require_equal('observation', observation, row['observation'].split('\n\nTraining hint:', 1)[0], turn)
        require_equal('scene_before', graph.current_scene, row['scene_before'], turn)
        action = row['executed_action']
        no_op = action is None or action == 'memo()'
        if no_op:
            # Memory pagination and format errors do not execute an engine command.
            feedback = row['feedback']
            noops += 1
        else:
            with redirect_stdout(io.StringIO()):
                feedback = display_text(graph.react(action), args.game)
            require_equal('feedback', feedback, row['feedback'], turn)
            graph_actions += 1
        scene, item, state = TERMINALS[args.game]
        terminal = graph.scenes[scene].items[item]['item']
        escaped = terminal.current_state == state and not terminal.interactable
        checks = dict(scene_after=graph.current_scene, key_steps=gv.count.key_steps,
                      tools_collected=gv.count.tool_collected,
                      key_steps_delta=gv.count.key_steps-before_keys,
                      tools_collected_delta=gv.count.tool_collected-before_tools,
                      actual_escape=escaped)
        for name, value in checks.items():
            require_equal(name, value, row[name], turn)
        if turn >= args.start_turn and not args.check:
            print(f"\n{'=' * 60}\nTurn {turn} | {row['scene_before']} -> {row['scene_after']}")
            print(observation)
            if row.get('hint'):
                print('\nHint (recorded):', row['hint'].get('text', row['hint']))
            print('\nPlan (recorded):', row.get('plan_after') or '(none)')
            print('Action:', action if action is not None else '(format error; no action executed)')
            print('Feedback' + (' (recorded)' if no_op else ' (replayed)') + ':', feedback)
            print(f"Progress: {gv.count.key_steps} | Tools collected: {gv.count.tool_collected} | Escaped: {escaped}")
            shown += 1
            if turn < len(rows)-1 and (args.end_turn is None or turn < args.end_turn):
                if args.auto:
                    time.sleep(args.delay)
                else:
                    try:
                        if input('\nEnter: next turn / q: quit > ').strip().lower() == 'q':
                            print(f'Stopped after turn {turn}; checked {turn+1} turns.')
                            return
                    except EOFError:
                        print(f'Input ended after turn {turn}; checked {turn+1} turns.')
                        return
        if args.end_turn is not None and turn >= args.end_turn:
            break
    full = turn == len(rows)-1
    if full:
        require_equal('final escape', escaped, entry['actual_escape'], turn)
    print(f"{'FULL' if full else 'PARTIAL'} replay PASS: {turn+1} turns, {graph_actions} engine actions, "
          f'{noops} memory/format no-ops, {shown} displayed; escaped={escaped}.')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--list', action='store_true')
    parser.add_argument('--method', choices=['baseline', 'ppo', 'sft', 'gail'], default='sft')
    parser.add_argument('--game', choices=TERMINALS, default='game2-1-easy')
    parser.add_argument('--seed', type=int, default=1601)
    parser.add_argument('--start-turn', type=int, default=0, help='First displayed turn (zero-based); earlier actions are replayed silently.')
    parser.add_argument('--end-turn', type=int, help='Last replayed turn, inclusive.')
    parser.add_argument('--auto', action='store_true', help='Advance automatically instead of waiting for Enter.')
    parser.add_argument('--delay', type=float, default=0.3)
    parser.add_argument('--check', action='store_true', help='Verify replay without printing each turn or pausing.')
    args = parser.parse_args()
    if args.start_turn < 0 or args.delay < 0 or (args.end_turn is not None and args.end_turn < args.start_turn):
        parser.error('Turn indices and delay must be nonnegative; end-turn must be >= start-turn.')
    try:
        run(args)
    except (ValueError, OSError, KeyError, ImportError) as error:
        parser.exit(1, f'Replay failed: {error}\n')
    except KeyboardInterrupt:
        print('\nReplay stopped.')


if __name__ == '__main__':
    main()
