"""NAS의 PPO 로그를 CPU로 재생해 입력·행동·보상·실제 탈출 기록을 대조한다."""

import argparse
from collections import Counter
import contextlib
import hashlib
import io
import json
from pathlib import Path
from types import SimpleNamespace

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import play_escape_deepseek as runner
from train_escape_ppo import Episode


def audit(root):
    manifest = json.loads((root / 'manifest.json').read_text())
    # 실행 당시와 다른 구현을 사용한 재생은 동일성 검증으로 취급하지 않는다.
    for name in ['play_escape_deepseek.py', 'escape_rewards.py', 'train_escape_ppo.py']:
        actual = hashlib.sha256((runner.PROJECT_DIR / name).read_bytes()).hexdigest()
        if actual != manifest['source_sha256'][name]:
            raise ValueError(f'Source mismatch: {name}; use the archived source for replay')
    game_path = runner.REPO_DIR / 'data/game1-1-easy.yaml'
    if hashlib.sha256(game_path.read_bytes()).hexdigest() != manifest['game_sha256']:
        raise ValueError('Game source mismatch')
    model_path = snapshot_download(repo_id=manifest['model'], revision=manifest['revision'],
                                  cache_dir=runner.CACHE_DIR, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    args = SimpleNamespace(**manifest['settings'])
    episode = None
    counts = Counter()
    last_group = None
    results = []
    lines = (root / 'events.jsonl').read_text().splitlines()
    for index, line in enumerate(lines):
        try:
            row = json.loads(line)
        except json.JSONDecodeError:
            if index == len(lines) - 1:
                break
            raise
        if row['event'] in ['evaluation', 'update', 'end', 'error']:
            results.append(row)
        if row['event'] != 'step':
            continue
        group = (row['phase'], row['seed'])
        if group != last_group or row['turn'] == 0:
            episode = Episode(game_path)
        last_group = group
        assert row['turn'] == episode.turn, ('turn', row['phase'], row['turn'])
        observation, messages, prompt, inputs, dropped = episode.inputs(tokenizer, args)
        assert observation == row['observation'], ('observation', group, row['turn'])
        assert messages == row['input_messages'], ('messages', group, row['turn'])
        assert inputs['input_ids'][0].tolist() == row['input_token_ids'], ('tokens', group, row['turn'])
        assert hashlib.sha256(prompt.encode()).hexdigest() == row['prompt_sha256']
        with contextlib.redirect_stdout(io.StringIO()):
            result = runner.react_to_output(episode.game, row['output_without_eos'], row['generation_truncated'])
        scored = episode.tracker.score(episode.game, result)
        for key, value in {**result, **scored}.items():
            assert row[key] == value, (group, row['turn'], key, row[key], value)
        episode.history.append(dict(position=result['scene_before'], action=result['action'],
                                    parse_error=result['parse_error'], feedback=result['feedback']))
        episode.turn += 1
        counts[row['phase']] += 1
    return dict(verified_turns=dict(counts), milestones=results)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('run_dir', type=Path)
    arguments = parser.parse_args()
    print(json.dumps(audit(arguments.run_dir), ensure_ascii=False, indent=2))
