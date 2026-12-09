"""Play the original EscapeBench environment without a model or GPU."""
import argparse
from pathlib import Path
import sys


ROOT = Path(__file__).resolve().parents[1]
GAMES = ('game1-1-easy', 'game2-1-easy', 'game3-2-easy')


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=GAMES, default=GAMES[0])
    parser.add_argument('--check', action='store_true', help='Load and describe the scene, then exit.')
    args = parser.parse_args()
    engine = ROOT / 'EscapeBench' / 'src'
    if not (engine / 'env' / 'graph.py').is_file():
        parser.error('Run git submodule update --init --recursive first.')
    sys.path.insert(0, str(engine))
    try:
        from env.graph import Graph
        from env import global_vars
    except ModuleNotFoundError as error:
        if error.name == 'yaml':
            parser.error('Install PyYAML: python -m pip install PyYAML==6.0.1')
        raise

    global_vars.reset_global_vars()
    game = Graph(str(ROOT / 'EscapeBench' / 'data' / f'{args.game}.yaml'), use_index=True)
    print('Commands: click(N), move(N), apply(TOOL, ITEM), input(TEXT, ITEM), craft(TOOL, TOOL)')
    print('Type exit to quit. Use the numbers shown in the current scene.')
    while True:
        print('\n' + game.describe())
        if args.check:
            return
        try:
            action = input('\nAction> ').strip()
        except (EOFError, KeyboardInterrupt):
            print('\nBye.')
            return
        if action.lower() == 'exit':
            return
        if not action:
            continue
        feedback = game.react(action)
        print(feedback)
        if 'game end' in feedback.lower():
            return


if __name__ == '__main__':
    main()
