"""허용된 자체/환경 객체만 기본형으로 저장하고 순환 참조까지 복원한다."""
from collections import Counter, deque
import hashlib
import importlib
import json
import os
from pathlib import Path
import random

import torch

CLASSES = (
    'escape_honeypot.HoneypotEpisode', 'escape_honeypot.HoneypotGraph', 'escape_honeypot.HoneypotReward',
    'env.scene.Scene', 'env.item.Item', 'env.tool.Tool', 'env.bag.Bag', 'env.global_vars.Count',
    'escape_rewards.RewardConfig', 'escape_training_hints.TrainingHints',
    'escape_observation_memo.ObservationMemo', 'escape_repeat_reward.RepeatFailureCounter',
    'escape_hint_thinking.HintController',
)


def registry():
    return {name: getattr(importlib.import_module(name.rsplit('.', 1)[0]), name.rsplit('.', 1)[1]) for name in CLASSES}


def encode_graph(root):
    nodes, seen = [], {}
    allowed = registry()
    def encode(value):
        if value is None or type(value) in (str, int, float, bool):
            return value
        ident = id(value)
        if ident in seen:
            return {'ref': seen[ident][0]}
        index = len(nodes); seen[ident] = (index, value); nodes.append(None)
        kind = type(value).__name__
        if type(value) in (dict, Counter):
            node = dict(kind=kind, values=[[encode(k), encode(v)] for k, v in value.items()])
        elif type(value) in (list, tuple, set, deque):
            ordered = sorted(value, key=repr) if type(value) is set else value
            node = dict(kind=kind, values=[encode(v) for v in ordered])
            if type(value) is deque:
                node['maxlen'] = value.maxlen
        else:
            name = type(value).__module__ + '.' + type(value).__name__
            if name not in allowed or type(value) is not allowed[name]:
                raise TypeError(f'저장 허용 목록에 없는 객체: {name}')
            fields = {k: v for k, v in vars(value).items() if k != 'memo_tokenizer'}
            node = dict(kind='object', cls=name, values=encode(fields))
        nodes[index] = node
        return {'ref': index}
    entry = encode(root)
    return dict(root=entry, nodes=nodes)


def decode_graph(data):
    allowed = registry(); built = {}
    def decode(value):
        if not isinstance(value, dict):
            return value
        index = value['ref']
        if index in built:
            return built[index]
        node = data['nodes'][index]; kind = node['kind']
        if kind == 'object':
            obj = object.__new__(allowed[node['cls']]); built[index] = obj
            obj.__dict__.update(decode(node['values']))
        elif kind in ('dict', 'Counter'):
            obj = {} if kind == 'dict' else Counter(); built[index] = obj
            for k, v in node['values']:
                obj[decode(k)] = decode(v)
        elif kind == 'tuple':
            obj = tuple(decode(v) for v in node['values']); built[index] = obj
        else:
            obj = {'list': list, 'set': set, 'deque': lambda: deque(maxlen=node['maxlen'])}[kind]()
            built[index] = obj
            for v in node['values']:
                (obj.add if kind == 'set' else obj.append)(decode(v))
        return obj
    return decode(data['root'])


def snapshot_episode(episode):
    from train_escape_ppo_qwen35 import runner
    g = runner.global_vars
    return encode_graph(dict(episode=episode, count=g.count, bag=g.bag, completed_acts=g.completed_acts))


def restore_episode(data):
    from train_escape_ppo_qwen35 import runner
    bundle = decode_graph(data)
    for name in ('count', 'bag', 'completed_acts'):
        setattr(runner.global_vars, name, bundle[name])
    episode = bundle['episode']; episode.memo_tokenizer = None
    return episode


def rng_state():
    return dict(python=random.getstate(), torch=torch.get_rng_state(),
                cuda=torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [])


def restore_rng(state):
    random.setstate(state['python']); torch.set_rng_state(state['torch'])
    if state['cuda']:
        if not torch.cuda.is_available():
            raise ValueError('CUDA RNG를 CPU 실행에 복원할 수 없습니다')
        torch.cuda.set_rng_state_all(state['cuda'])


def sha256(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def save_atomic(root, payload):
    """완료한 안전 경계만 커밋한다. 이전 체크포인트는 다음 커밋까지 보존한다."""
    root = Path(root); root.mkdir(parents=True, exist_ok=True)
    pointer = root/'latest.json'
    previous = json.loads(pointer.read_text()) if pointer.exists() else None
    generation = previous['generation'] + 1 if previous else 0
    path = root/f'state_{generation:06d}.pt'
    temp = root/'state.tmp'
    with temp.open('wb') as stream:
        torch.save(payload, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, path)
    meta = dict(generation=generation, file=path.name, sha256=sha256(path))
    temp = root/'latest.tmp'
    with temp.open('w') as stream:
        json.dump(meta, stream); stream.flush(); os.fsync(stream.fileno())
    os.replace(temp, pointer)
    fd = os.open(root, os.O_RDONLY)
    try: os.fsync(fd)
    finally: os.close(fd)
    # 직전 세대 하나도 보존하며 pointer에 연결되지 않은 실패 저장은 무시한다.
    for old in root.glob('state_*.pt'):
        if int(old.stem.split('_')[1]) < generation - 1:
            old.unlink()
    return meta


def load_atomic(root):
    root = Path(root); meta = json.loads((root/'latest.json').read_text())
    if meta['file'] != f"state_{meta['generation']:06d}.pt":
        raise ValueError('잘못된 체크포인트 포인터')
    path = root/meta['file']
    if sha256(path) != meta['sha256']:
        raise ValueError('체크포인트 해시 불일치')
    return torch.load(path, map_location='cpu', weights_only=True)
