"""고정 9B snapshot 다운로드와 전체 파일 크기/해시 및 CPU 로딩 검증."""

import argparse
from datetime import datetime, timezone, timedelta
import hashlib
import json
from pathlib import Path
import time
import urllib.request

from huggingface_hub import snapshot_download
from safetensors import safe_open
from transformers import AutoTokenizer, Qwen3_5Config

from qwen35_9b_config import MODEL_ID, REVISION, CACHE_DIR, LOG_ROOT


def verify_file(path, expected):
    size = path.stat().st_size
    if size != expected['size']:
        raise ValueError(f'파일 크기 불일치: {path.name}')
    lfs = expected.get('lfs')
    digest = hashlib.sha256() if lfs else hashlib.sha1()
    if not lfs:
        digest.update(f'blob {size}\0'.encode())
    with path.open('rb') as stream:
        for block in iter(lambda: stream.read(8 * 1024 * 1024), b''):
            digest.update(block)
    actual = digest.hexdigest()
    wanted = lfs['sha256'] if lfs else expected['blobId']
    if actual != wanted:
        raise ValueError(f'파일 해시 불일치: {path.name}')
    return dict(name=expected['rfilename'], bytes=size, algorithm='sha256' if lfs else 'git_blob_sha1',
                digest=actual, verified=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--verify_only', action='store_true')
    args = parser.parse_args()
    root = LOG_ROOT / ('download_' + datetime.now(timezone(timedelta(hours=9))).strftime('%Y%m%d_%H%M%S'))
    root.mkdir(parents=True, exist_ok=False)
    started = time.monotonic()
    print('Download audit:', root, flush=True)
    url = f'https://huggingface.co/api/models/{MODEL_ID}/revision/{REVISION}?blobs=true'
    with urllib.request.urlopen(url, timeout=30) as response:
        metadata = json.load(response)
    if metadata['sha'] != REVISION:
        raise ValueError('요청한 revision과 공식 메타데이터가 다릅니다')
    files = metadata['siblings']
    (root / 'remote_files.json').write_text(json.dumps(dict(model=MODEL_ID, revision=REVISION,
        files=files), ensure_ascii=False, indent=2))
    print('Files:', len(files), 'total bytes:', sum(f['size'] for f in files), flush=True)
    path = Path(snapshot_download(MODEL_ID, revision=REVISION, cache_dir=CACHE_DIR,
                                  max_workers=2, local_files_only=args.verify_only))
    verified = []
    for expected in files:
        verified.append(verify_file(path / expected['rfilename'], expected))
        print('Verified:', expected['rfilename'], flush=True)
    index = json.loads((path / 'model.safetensors.index.json').read_text())
    grouped = {}
    for key, shard in index['weight_map'].items():
        grouped.setdefault(shard, set()).add(key)
    for shard, names in grouped.items():
        with safe_open(path / shard, framework='pt', device='cpu') as handle:
            if set(handle.keys()) != names:
                raise ValueError(f'가중치 인덱스/헤더 불일치: {shard}')
    config = Qwen3_5Config.from_pretrained(path, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    messages = [dict(role='user', content='Action: click(1)')]
    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                          enable_thinking=False)
    if not prompt.endswith('<think>\n\n</think>\n\n'):
        raise ValueError('non-thinking 템플릿 경계가 예상과 다릅니다')
    result = dict(model=MODEL_ID, revision=REVISION, snapshot=str(path),
                  files=verified, all_verified=True, shards=len(grouped),
                  tensor_count=len(index['weight_map']), text_config=config.text_config.to_dict(),
                  tokenizer_class=type(tokenizer).__name__, vocab_size=len(tokenizer),
                  chat_end_token_id=tokenizer.convert_tokens_to_ids('<|im_end|>'),
                  elapsed_seconds=time.monotonic() - started, gpu_used=False)
    (root / 'verification.json').write_text(json.dumps(result, ensure_ascii=False, indent=2))
    print('ALL VERIFIED:', path, 'elapsed seconds:', round(result['elapsed_seconds'], 1), flush=True)


if __name__ == '__main__':
    main()
