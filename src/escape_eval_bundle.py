"""Portable evaluation metadata. Never opens training state or provenance paths."""
import hashlib
import json
import math
from pathlib import Path
import struct

ROOT = Path(__file__).resolve().parents[1]
PROFILE = ROOT / 'configs' / 'evaluation_report.json'


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read_json(path):
    with Path(path).open(encoding='utf-8') as stream:
        return json.load(stream)


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def semantic_sha(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                     separators=(',', ':')).encode()).hexdigest()


def profile():
    return read_json(PROFILE)


def safe_relative(root, name):
    path = Path(name)
    require(not path.is_absolute() and '..' not in path.parts, f'Invalid relative file: {name}')
    result = root / path
    require(result.is_file(), f'Missing file: {result}')
    return result


def tensor_headers(path):
    with path.open('rb') as stream:
        size = struct.unpack('<Q', stream.read(8))[0]
        require(0 < size < min(path.stat().st_size, 16 * 1024 * 1024), f'Invalid safetensors header: {path}')
        headers = json.loads(stream.read(size))
    tensors = {k: v for k, v in headers.items() if k != '__metadata__'}
    for key, info in tensors.items():
        require(info['dtype'] == 'F32', f'Expected original FP32 Adapter: {key}')
        start, end = info['data_offsets']
        require(0 <= start <= end <= path.stat().st_size - size - 8, f'Invalid tensor range: {key}')
        require(end - start == 4 * math.prod(info['shape']), f'Invalid tensor size: {key}')
    return tensors


def read_bundle(directory, expected):
    directory = Path(directory).resolve()
    # Absolute paths inside these documents are provenance only.
    train = read_json(directory / 'manifest.json')
    evaluation = read_json(directory / 'evaluation_manifest.json')
    for field in ('model', 'revision', 'games', 'seeds', 'turns', 'settings', 'instruction_by_mode'):
        require(evaluation.get(field) == expected[field], f'evaluation_manifest conflict/missing field: {field}')
    require(train.get('instruction_by_mode') == expected['instruction_by_mode'], 'Training/evaluation Prompt conflict')
    if train.get('training_protocol') == 'multienv_potential_ppo_v1':
        method = 'PPO'
    elif train.get('training_protocol') == 'multienv_sft_gail_ppo_v1' and train.get('method') == 'SFT+GAIL-PPO':
        method = 'SFT+GAIL-PPO'
    elif train.get('config', {}).get('protocol') == 'escape_expert_bc_v1':
        method = 'SFT'
    else:
        raise ValueError('Unsupported or missing training protocol')
    if method != 'SFT':
        for field in ('model', 'revision'):
            require(train.get(field) == expected[field], f'Training metadata conflict: {field}')
    adapter = directory / 'adapter'
    config = read_json(adapter / 'adapter_config.json')
    for field, value in {'peft_type': 'LORA', 'r': 8, 'lora_alpha': 16, 'lora_dropout': 0., 'bias': 'none', 'task_type': 'CAUSAL_LM', 'modules_to_save': None, 'use_dora': False}.items():
        require(field in config and config[field] == value, f'Adapter configuration conflict: {field}')
    require(config.get('revision') in (None, expected['revision']), 'Adapter revision conflicts with evaluation')
    targets = {k.split('.lora_')[0].rsplit('.', 1)[-1] for k in expected['adapter_shapes']}
    require(set(config['target_modules']) == targets, 'Adapter target modules conflict')
    index = adapter / 'adapter_model.safetensors.index.json'
    if index.is_file():
        mapping = read_json(index)['weight_map']
        weights = [safe_relative(adapter, name) for name in sorted(set(mapping.values()))]
    else:
        mapping = None
        weights = [safe_relative(adapter, 'adapter_model.safetensors')]
    headers = {}
    for weight in weights:
        values = tensor_headers(weight)
        require(not (headers.keys() & values.keys()), 'Duplicate Adapter tensor')
        if mapping is not None:
            require(all(mapping.get(k) == str(weight.relative_to(adapter)) for k in values), 'Adapter index/shard mismatch')
        headers.update(values)
    require({k: v['shape'] for k, v in headers.items()} == expected['adapter_shapes'], 'Adapter key/shape mismatch')
    if mapping is not None:
        require(set(mapping) == set(headers), 'Adapter index contains missing tensors')
    return dict(method=method, directory=str(directory), adapter=str(adapter),
                evaluation_manifest=evaluation, training_manifest=train,
                weights=[str(p) for p in weights], tensor_count=len(headers),
                metadata_sha256={name: sha256(directory / name) for name in
                                 ('manifest.json', 'evaluation_manifest.json', 'adapter/adapter_config.json')})


def check_local_model(path, expected):
    path = Path(path).resolve()
    config = read_json(path / 'config.json')
    wanted = expected['model_config']
    require(config.get('model_type') == wanted['model_type'], 'Base model architecture mismatch')
    require(config.get('text_config') == wanted['text_config'], 'Base text configuration differs from report revision')
    claims = []
    for claim in (config.get('_commit_hash'), config.get('text_config', {}).get('_commit_hash')):
        if claim:
            require(claim == expected['revision'], f'Base config revision conflict: {claim}')
            claims.append(dict(kind='config_commit', value=claim))
    if path.parent.name == 'snapshots':
        require(path.name == expected['revision'], f'Hugging Face snapshot revision conflict: {path.name}')
        claims.append(dict(kind='snapshot_directory', value=path.name))
    index = path / 'model.safetensors.index.json'
    if index.is_file():
        weights = sorted(set(read_json(index)['weight_map'].values()))
    else:
        weights = ['model.safetensors']
    for name in weights:
        safe_relative(path, name)
    return dict(path=str(path), expected_model=expected['model'], expected_revision=expected['revision'],
                revision_status='declared_not_content_verified' if claims else 'unverified',
                revision_evidence=claims, architecture_matches=True,
                model_identity_status='expected_id_with_matching_configuration',
                weights_sha256_verified=False, weight_files=weights)


def check_tokenizer(tokenizer, expected):
    actual = dict(vocab_sha256=semantic_sha(tokenizer.get_vocab()),
                  chat_template_sha256=semantic_sha(tokenizer.chat_template),
                  length=len(tokenizer), eos_token_id=tokenizer.eos_token_id,
                  pad_token_id=tokenizer.pad_token_id)
    require(actual == expected['tokenizer'], 'Tokenizer vocabulary, special tokens or chat template differs from report')
    return dict(**actual, matches_report=True)


def check_environment(expected):
    environment = ROOT / 'EscapeBench'
    for name, digest in expected['environment_sha256'].items():
        path = environment / name
        require(path.is_file(), f'Missing EscapeBench file: {path}; initialize the pinned submodule')
        require(sha256(path) == digest, f'EscapeBench file differs from report: {name}')
    return environment
