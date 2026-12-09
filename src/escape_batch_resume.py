"""기존 평가 로그 재생과 새 평가의 원자적 상태 체크포인트. GPU 계산 없음."""
import copy
import hashlib
import json
import os
from pathlib import Path
import pickle
import uuid
from types import SimpleNamespace

import torch
import play_escape_qwen35_9b_batch_scenarios as entry

SCHEMA = 1
DECODED = ('raw_output', 'output_without_eos', 'stopped_on_eos',
           'stop_token_id', 'generation_truncated')


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b''):
            digest.update(chunk)
    return digest.hexdigest()


def verify_sources(manifest):
    """기록된 실행 코드·환경·설정이 바뀌면 자동 복원을 거부한다."""
    mismatch = []
    for name, expected in manifest['source_sha256'].items():
        path = entry.base.WORKSPACE / name
        if not path.is_file() or sha(path) != expected:
            mismatch.append(name)
    if mismatch:
        raise ValueError(f'원본 소스 불일치: {mismatch}')
    if manifest['model'] != entry.base.goal.MODEL_ID or manifest['revision'] != entry.base.goal.REVISION:
        raise ValueError('모델/revision 불일치')
    if manifest['training_updates'] or manifest['adapter_loaded']:
        raise ValueError('동결 원본 Baseline만 지원합니다')


def replay(run, tokenizer, progress=None):
    """호출 시점의 완전한 JSONL 행까지만 재생한다. 모델을 호출하지 않는다."""
    run = Path(run).resolve()
    manifest = json.loads((run / 'manifest.json').read_text())
    verify_sources(manifest)
    if manifest.get('resume_origin'):
        raise ValueError('후속 실행의 로그는 단독 초기 궤적이 아닙니다. 해당 checkpoint를 사용하세요')
    cfg = SimpleNamespace(**manifest['settings'])
    branches = entry.make_branches(manifest['games'], manifest['seeds'], cfg)
    by_id = {b.id: b for b in branches}
    digest = hashlib.sha256()
    offset = count = 0
    limit = (run / 'events.jsonl').stat().st_size
    with (run / 'events.jsonl').open('rb') as stream:
        while stream.tell() < limit:
            raw = stream.readline(limit - stream.tell())
            if not raw.endswith(b'\n'):
                break
            expected = json.loads(raw)
            digest.update(raw); offset = stream.tell()
            if expected.get('event') != 'step':
                continue
            b = by_id[expected['branch_id']]
            if expected['turn'] != b.episode.turn:
                raise ValueError(f'턴 누락/중복: {b.id} {expected["turn"]}')
            p = b.prepare(tokenizer, cfg)
            checks = dict(observation=p['observation'], input_messages=p['messages'],
                          input_token_ids=p['ids'], hint=p['hint'], plan_before=p['plan_before'],
                          thinking=p['selected'].thinking,
                          prompt_sha256=hashlib.sha256(p['prompt'].encode()).hexdigest())
            for key, value in checks.items():
                if expected[key] != value:
                    raise ValueError(f'재생 입력 불일치 {b.id} turn={b.episode.turn} field={key}')
            got = b.commit(p, {k: expected[k] for k in DECODED},
                           expected['response_token_ids'], expected['batch_seconds'],
                           lambda *a, **kw: None)
            for key, value in got.items():
                if key not in expected or expected[key] != value:
                    raise ValueError(f'재생 결과 불일치 {b.id} turn={expected["turn"]} field={key}')
            count += 1
            if progress and count % 500 == 0:
                progress(count)
    if not count:
        raise ValueError('복원 가능한 완료 턴이 없습니다')
    origin = dict(kind='verified_log_replay', run=str(run), manifest_sha256=sha(run/'manifest.json'),
                  events_prefix_bytes=offset, events_prefix_sha256=digest.hexdigest(),
                  steps_verified=count, rng_policy='new_continuation_seed_required',
                  next_turns={b.id: b.episode.turn for b in branches})
    return branches, manifest, origin


def branch_fingerprint(branch, tokenizer, cfg):
    """체크포인트 로드 후 입력과 공개되지 않는 세계 상태도 검증한다."""
    p = branch.prepare(tokenizer, cfg)
    with branch.activate():
        world = entry.completed_item_signature(branch.episode.game)
        result = branch.result(cfg.eval_turns, 'checkpoint')
    return dict(prompt_sha256=hashlib.sha256(p['prompt'].encode()).hexdigest(),
                thinking=p['selected'].thinking, hint=p['hint'], world_sha256=world,
                result=result)


def save_checkpoint(directory, branches, manifest, origin, runtime=None, rng_records=None):
    """완료된 행동 경계에서 저장. tokenizer/모델은 제외하고 RNG는 CPU 텐서로 보존한다."""
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    packed = []
    for b in branches:
        clone = copy.copy(b)
        clone.episode = copy.copy(b.episode)
        clone.episode.memo_tokenizer = None
        clone.generator = None
        saved = (rng_records or {}).get(b.id, {})
        packed.append(dict(branch=clone,
                           rng=saved.get('rng') if b.generator is None else b.generator.get_state().cpu(),
                           rng_device=saved.get('rng_device') if b.generator is None else str(b.generator.device)))
    payload = pickle.dumps(dict(schema=SCHEMA, branches=packed, manifest=manifest,
                                origin=origin, runtime=runtime or {}), protocol=5)
    name = f'checkpoint_{sum(b.episode.turn for b in branches):08d}_{uuid.uuid4().hex[:8]}'
    staging = directory / ('.' + name)
    staging.mkdir()
    path = staging / 'state.pkl'
    with path.open('wb') as stream:
        stream.write(payload); stream.flush(); os.fsync(stream.fileno())
    metadata = dict(schema=SCHEMA, sha256=hashlib.sha256(payload).hexdigest(),
                    turns={b.id:b.episode.turn for b in branches}, origin=origin,
                    source_sha256=manifest['source_sha256'],
                    trusted_local_pickle_only=True)
    with (staging/'metadata.json').open('w') as stream:
        json.dump(metadata, stream, ensure_ascii=False, indent=2)
        stream.flush(); os.fsync(stream.fileno())
    destination = directory/name
    os.replace(staging, destination)
    latest = directory/('.LATEST_' + uuid.uuid4().hex)
    with latest.open('w') as stream:
        stream.write(name+'\n');stream.flush();os.fsync(stream.fileno())
    os.replace(latest, directory/'LATEST')
    return destination


def load_checkpoint(path):
    """이 프로젝트에서 생성한 신뢰 가능한 로컬 pickle만 입력한다."""
    path = Path(path).resolve()
    if (path/'LATEST').is_file():
        path = path/(path/'LATEST').read_text().strip()
    metadata = json.loads((path/'metadata.json').read_text())
    payload = (path/'state.pkl').read_bytes()
    if metadata['schema'] != SCHEMA or hashlib.sha256(payload).hexdigest() != metadata['sha256']:
        raise ValueError('체크포인트 무결성 오류')
    # 임의 외부 pickle을 안전하게 만드는 검사가 아니다. 신뢰하는 자체 산출물만 허용한다.
    data = pickle.loads(payload)
    verify_sources(data['manifest'])
    if data['schema'] != SCHEMA:
        raise ValueError('지원하지 않는 체크포인트 버전')
    branches = [item['branch'] for item in data['branches']]
    if {b.id:b.episode.turn for b in branches} != metadata['turns']:
        raise ValueError('체크포인트 턴 불일치')
    data['path'] = str(path)
    return data


def attach_generators(data, device='cuda', continuation_seed=None):
    """기존 체크포인트 RNG를 복원하거나, 구 로그 재생에는 명시적 후속 seed를 사용한다."""
    missing = any(item['rng'] is None for item in data['branches'])
    if missing and continuation_seed is None:
        raise ValueError('기존 로그에 RNG 상태가 없습니다. --continuation_seed를 명시하세요')
    if not missing and continuation_seed is not None:
        raise ValueError('저장된 RNG가 있으므로 continuation_seed로 덮어쓸 수 없습니다')
    for item in data['branches']:
        b = item['branch']; generator = torch.Generator(device=device)
        if item['rng'] is not None:
            if torch.device(item['rng_device']).type != torch.device(device).type:
                raise ValueError('CPU/CUDA RNG 종류가 다릅니다')
            generator.set_state(item['rng'])
        else:
            key = f'{b.id}:continuation:{continuation_seed}:{b.episode.turn}'
            generator.manual_seed(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big') % (2**63))
        b.generator = generator
    return [item['branch'] for item in data['branches']]
