"""실제 4B 금고 입력을 그대로 사용한 9B 단기 진단. 전체 게임/학습을 실행하지 않는다."""

import argparse
import contextlib
import hashlib
import io
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import time
import uuid

import torch
from transformers import AutoTokenizer

import play_escape_qwen35 as runner
from qwen35_9b_config import MODEL_ID, REVISION, LOG_ROOT

SOURCE_RUN = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_escape_goal/20261124_185111_2f1494cc')
SEEDS = (202, 203, 204)


def sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def select_cases(source):
    manifest = json.loads((source / 'manifest.json').read_text())
    if manifest.get('policy_kind') != 'base_model' or not manifest.get('memo', {}).get('enabled'):
        raise ValueError('비교 입력은 원본4B+메모 실행에서 가져와야 합니다')
    selected, last = [], -1000
    with (source / 'events.jsonl').open() as stream:
        for line in stream:
            event = json.loads(line)
            if event['event'] != 'step' or event['scene_before'] != 'left cabinet close-up':
                continue
            text = '\n'.join(m['content'] for m in event['input_messages'])
            if (event['turn'] < last + 100 or 'AMDG' not in text
                    or 'A=4 D=1 G=3 M=7' not in text or '4713' in text
                    or not (event.get('action') or '').startswith('input(')):
                continue
            selected.append(dict(turn=event['turn'], input_messages=event['input_messages'],
                                 source_action=event['action'], source_feedback=event['feedback'],
                                 source_input_tokens=event['input_tokens'],
                                 source_prompt_sha256=event['prompt_sha256'],
                                 key_steps=event['key_steps'], tools_collected=event['tools_collected']))
            last = event['turn']
            if len(selected) == 3:
                break
    if len(selected) != 3:
        raise ValueError('두 단서가 있고 정답 없는 기존 입력3개를 찾지 못했습니다')
    return dict(source_run=str(source), source_manifest_sha256=sha256(source/'manifest.json'),
                source_events_sha256=sha256(source/'events.jsonl'), cases=selected,
                selection='first 3 safe input attempts with both observed clues; >=100 turns apart',
                seeds=list(SEEDS), model=MODEL_ID, revision=REVISION)


def replay_before(source, turn):
    """기존 행동으로 새 CPU 게임을 복원한다. 메모는 환경에 영향을 주지 않는다."""
    runner.global_vars.reset_global_vars()
    game = runner.Graph(str(runner.REPO_DIR / 'data/game1-1-easy.yaml'), use_index=True)
    with (source/'events.jsonl').open() as stream, contextlib.redirect_stdout(io.StringIO()):
        for line in stream:
            event = json.loads(line)
            if event['event'] != 'step':
                continue
            game.describe()
            if game.current_scene != event['scene_before']:
                raise ValueError(f"재생 장소 불일치: {event['turn']}")
            if event['turn'] == turn:
                return game
            if event['action'] and event['action'] != 'memo()':
                game.react(event['action'])
            if (runner.global_vars.count.key_steps != event['key_steps'] or
                    runner.global_vars.count.tool_collected != event['tools_collected']):
                raise ValueError(f"재생 진척 불일치: {event['turn']}")
    raise ValueError('재생 대상 턴이 없습니다')


def judge_output(source, turn, decoded):
    # 정답/환경 판정은 생성이 끝난 뒤에만 수행하며 입력에 추가하지 않는다.
    game = replay_before(source, turn)
    output = decoded['output_without_eos']
    is_memo = (not decoded['generation_truncated'] and
               re.fullmatch(r'(?:Action:[ \t]*)?memo\(\)', output.strip(), re.IGNORECASE))
    if is_memo:
        return dict(action='memo()', format_valid=True, safe_opened=False,
                    feedback='메모 재조회 선택. 이 진단은 한 행동만 평가합니다.')
    with contextlib.redirect_stdout(io.StringIO()):
        result = runner.react_to_output(game, output, truncated=decoded['generation_truncated'])
    result['safe_opened'] = not game.scenes['left cabinet close-up'].items['safe']['item'].interactable
    return result


def load_cases(path):
    data = json.loads(path.read_text())
    if data['model'] != MODEL_ID or data['revision'] != REVISION or data['seeds'] != list(SEEDS):
        raise ValueError('진단 모델/revision/seed 설정 불일치')
    # 추출 뒤 임의로 정답이나 설명이 붙지 않았는지 원본 로그와 정확히 대조한다.
    if data != select_cases(Path(data['source_run'])):
        raise ValueError('진단 입력이 원본 로그와 일치하지 않습니다')
    return data


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare_only', action='store_true')
    parser.add_argument('--source_run', type=Path, default=SOURCE_RUN)
    parser.add_argument('--cases', type=Path)
    parser.add_argument('--verification', type=Path)
    args = parser.parse_args(argv)
    if args.prepare_only:
        root = LOG_ROOT / ('cases_' + runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S'))
        root.mkdir(parents=True, exist_ok=False)
        data = select_cases(args.source_run)
        output = root/'cases.json'
        output.write_text(json.dumps(data, ensure_ascii=False, indent=2))
        print(output)
        print('Source turns:', [c['turn'] for c in data['cases']])
        return
    if not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available():
        parser.error('GPU 진단은 Slurm GPU 할당에서만 실행합니다')
    if not args.cases or not args.verification:
        parser.error('--cases와 --verification을 지정하세요')
    data = load_cases(args.cases)
    verification = json.loads(args.verification.read_text())
    if (not verification.get('all_verified') or verification['model'] != MODEL_ID
            or verification['revision'] != REVISION):
        raise ValueError('9B 파일 검증 기록이 일치하지 않습니다')
    path = Path(verification['snapshot'])
    if path.name != REVISION:
        raise ValueError('snapshot revision 경로 불일치')
    for entry in verification['files']:
        if (path/entry['name']).stat().st_size != entry['bytes']:
            raise ValueError('검증 이후 모델 파일 크기가 바뀌었습니다')
    root = LOG_ROOT / ('diagnostic_' + runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S')
                       + '_' + uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    (root/'source').mkdir()
    files = ['diagnose_escape_qwen35_9b.py', 'qwen35_9b_config.py', 'download_qwen35_9b.py',
             'test_qwen35_9b_diagnostic.py', 'run_diagnose_escape_qwen35_9b.sh',
             'play_escape_qwen35.py', 'play_escape_deepseek.py', 'escape_rewards.py',
             'QWEN35_9B_DIAGNOSTIC.md', 'qwen35_env/uv.lock']
    files += [str(p.relative_to(runner.PROJECT_DIR)) for p in (runner.REPO_DIR/'src/env').glob('*.py')]
    files += ['EscapeBench/data/game1-1-easy.yaml']
    hashes = {}
    for name in files:
        source = runner.PROJECT_DIR/name
        dest = root/'source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dest)
        hashes[name] = sha256(source)
    shutil.copy2(args.cases, root/'cases.json')
    shutil.copy2(args.verification, root/'verification.json')
    manifest = dict(model=MODEL_ID, revision=REVISION, source_run=data['source_run'],
                    source_turns=[c['turn'] for c in data['cases']], seeds=list(SEEDS),
                    slurm_job_id=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name(),
                    source_sha256=hashes, packages=runner.package_versions(),
                    cases_sha256=sha256(args.cases), verification_sha256=sha256(args.verification),
                    mode='fixed_recorded_prompts_single_action_diagnostic',
                    context_limit=4096, max_new_tokens=256, temperature=.7,
                    thinking=False, training_updates=0, adapter_loaded=False)
    (root/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('Diagnostic run:', root, flush=True)
    torch.set_num_threads(2)
    began, results, reason = time.monotonic(), [], 'error'
    def interrupt(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, interrupt)
    with (root/'events.jsonl').open('x') as stream:
        def log(event, **fields):
            stream.write(json.dumps(dict(event=event, timestamp_kst=runner.now(), **fields),
                                    ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
        try:
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            model, audit = runner.load_text_model(path)
            model.requires_grad_(False)
            model.eval()
            log('model_ready', loading_info=audit, parameters=sum(p.numel() for p in model.parameters()),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
            generation = runner.make_generation_config(tokenizer, model, dict(
                max_new_tokens=256, do_sample=True, temperature=.7, top_p=1., top_k=0,
                num_beams=1, repetition_penalty=1., use_cache=True))
            log('generation', settings=generation.to_dict())
            for case in data['cases']:
                prompt = tokenizer.apply_chat_template(case['input_messages'], tokenize=False,
                    add_generation_prompt=True, enable_thinking=False)
                if not prompt.endswith('<think>\n\n</think>\n\n'):
                    raise ValueError('non-thinking 템플릿 경계 불일치')
                inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
                size = inputs['input_ids'].shape[1]
                if size + 256 > 4096:
                    raise ValueError('기록 입력을 자르지 않고 수용할 수 없습니다')
                for seed in SEEDS:
                    torch.manual_seed(seed)
                    random.seed(seed)
                    tick = time.monotonic()
                    with torch.inference_mode():
                        output = model.generate(**inputs.to('cuda'), generation_config=generation)
                    response = output[0, size:].tolist()
                    decoded = runner.decode_response(tokenizer, response, generation)
                    seconds = time.monotonic() - tick
                    verdict = judge_output(Path(data['source_run']), case['turn'], decoded)
                    record = dict(source_turn=case['turn'], seed=seed, input_messages=case['input_messages'],
                        prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(), input_tokens=size,
                        input_token_ids=output[0, :size].tolist(), response_token_ids=response,
                        seconds=seconds, **decoded, **verdict)
                    results.append(record)
                    log('sample', **record)
                    print(f"source_turn={case['turn']} seed={seed} action={verdict.get('action')} "
                          f"safe_opened={verdict['safe_opened']} seconds={seconds:.2f}", flush=True)
            reason = 'completed'
        except KeyboardInterrupt:
            reason = 'interrupted'
            raise SystemExit(130)
        except Exception as error:
            log('error', error_type=type(error).__name__, message=str(error))
            raise
        finally:
            summary = dict(reason=reason, samples=len(results),
                safe_opened=sum(r['safe_opened'] for r in results),
                format_valid=sum(r['format_valid'] for r in results),
                memo_queries=sum(r.get('action') == 'memo()' for r in results),
                elapsed_seconds=time.monotonic()-began,
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                training_updates=0, full_game_escape_evaluated=False,
                note='실패 입력을 선택한 단일 행동 진단. 전체 게임 성공률이나 일반화 성능이 아니다.')
            (root/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            log('end', **summary)


if __name__ == '__main__':
    main()
