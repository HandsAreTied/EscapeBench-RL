"""원본9B 전체 게임 평가. job562의 관찰·메모·힌트 조건을 유지하고 학습하지 않는다."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import time
from types import SimpleNamespace
import uuid

import torch
from transformers import AutoTokenizer

import train_escape_ppo_qwen35 as trainer
from escape_observation_memo import MemoEpisode, memo_instruction, PAGE_TOKENS
from qwen35_9b_config import MODEL_ID, REVISION, CACHE_DIR, LOG_ROOT

runner = trainer.runner
WORKSPACE = Path(__file__).resolve().parents[1]
REFERENCE_RUN = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_escape_goal/20261124_185111_2f1494cc')
REFERENCE_SHA256 = '2c73da3f7a1e88059f66654b70989e3fc79f7fe8b91acf2eefa4f834a0338438'
VERIFICATION = LOG_ROOT / 'download_20261124_234330/verification.json'
EVAL_KEYS = ('eval_turns', 'eval_seeds', 'max_new_tokens', 'context_limit', 'memory',
             'temperature', 'episode_turns', 'hint_stuck_turns', 'hint_window_turns',
             'eval_hints', 'loop_tracking', 'loop_penalty', 'loop_window',
             'loop_visit_threshold', 'segment_reset_end')
SHARED_SOURCES = ('play_escape_qwen35.py', 'play_escape_deepseek.py', 'train_escape_ppo_qwen35.py',
                  'train_escape_ppo.py', 'ppo_core.py', 'escape_rewards.py', 'escape_loop_reward.py',
                  'escape_training_hints.py', 'escape_observation_memo.py')


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--max_turns', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=202)
    parser.add_argument('--log_dir', type=Path, default=LOG_ROOT/'escape_goal')
    parser.add_argument('--check', action='store_true', help='CPU에서 설정·파일·초기 입력만 검증')
    args = parser.parse_args(argv)
    if not 1 <= args.max_turns <= 4000 or not 0 <= args.seed < 2**32:
        parser.error('턴 수는1~4000, seed는[0,2**32)여야 합니다')
    if not args.check and not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU 추론은 Slurm 할당에서만 실행합니다. CPU 검사는 --check를 사용하세요')
    return args


def read_reference():
    path = REFERENCE_RUN/'manifest.json'
    if sha256(path) != REFERENCE_SHA256:
        raise ValueError('비교 기준 job562 manifest가 변경됐습니다')
    reference = json.loads(path.read_text())
    if (reference['policy_kind'] != 'base_model' or reference['smoke'] or
            not reference['memo']['enabled'] or reference['memo']['page_tokens'] != PAGE_TOKENS):
        raise ValueError('비교 기준은 원본4B+memo 본 실행이어야 합니다')
    if (reference['instruction'] != memo_instruction() or
            reference['base_instruction'] != runner.USER_INSTRUCTION):
        raise ValueError('job562와 실제 사용 지시문이 다릅니다')
    protected = list(SHARED_SOURCES) + [name for name in reference['source_sha256']
                                      if name.startswith(('EscapeBench/', 'qwen35_env/'))]
    for name in protected:
        if sha256(runner.PROJECT_DIR/name) != reference['source_sha256'][name]:
            raise ValueError(f'비교 환경/실행 로직이 변경됐습니다: {name}')
    return reference


def evaluation_settings(reference, args):
    values = {key: reference['settings'][key] for key in EVAL_KEYS}
    values.update(eval_turns=args.max_turns, eval_seeds=[args.seed])
    return SimpleNamespace(**values)


def verified_snapshot():
    verification = json.loads(VERIFICATION.read_text())
    expected = CACHE_DIR/('models--' + MODEL_ID.replace('/', '--'))/'snapshots'/REVISION
    if (verification['model'] != MODEL_ID or verification['revision'] != REVISION or
            not verification['all_verified'] or Path(verification['snapshot']) != expected):
        raise ValueError('9B 다운로드 검증 기록이 고정 모델/revision과 다릅니다')
    if len(verification['files']) != 16 or verification['shards'] != 4:
        raise ValueError('9B 파일 검증 기록이 불완전합니다')
    for entry in verification['files']:
        if not entry['verified'] or (expected/entry['name']).stat().st_size != entry['bytes']:
            raise ValueError(f"검증 이후 모델 파일이 바뀌었습니다: {entry['name']}")
    return expected


def freeze_base_model(model):
    if hasattr(model, 'peft_config') or any('lora_' in name for name, _ in model.named_parameters()):
        raise ValueError('원본9B 비교에는 LoRA 모델을 사용할 수 없습니다')
    model.requires_grad_(False)
    return model.eval()


def archive_sources(root, reference):
    # 새 실행기는 정리된 실제 경로를 기록한다. 과거 manifest를 수정하지 않는다.
    paths = [WORKSPACE/'src'/name for name in SHARED_SOURCES]
    paths += [Path(__file__), WORKSPACE/'src/qwen35_9b_config.py',
              WORKSPACE/'tests/test_escape_qwen35_9b_goal.py',
              WORKSPACE/'scripts/run_escape_qwen35_9b_goal.sh',
              WORKSPACE/'docs/QWEN35_9B_GOAL.md', WORKSPACE/'qwen35_env/pyproject.toml',
              WORKSPACE/'qwen35_env/uv.lock']
    paths += [WORKSPACE/name for name in reference['source_sha256'] if name.startswith('EscapeBench/')]
    hashes = {}
    for path in paths:
        name = str(path.relative_to(WORKSPACE))
        dest = root/'source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        hashes[name] = sha256(path)
    shutil.copy2(REFERENCE_RUN/'manifest.json', root/'reference_manifest.json')
    shutil.copy2(VERIFICATION, root/'model_verification.json')
    return hashes


def cpu_check(reference, settings, path):
    tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
    episode = MemoEpisode(runner.REPO_DIR/'data/game1-1-easy.yaml',
        hint_stuck_turns=settings.hint_stuck_turns, hint_window_turns=settings.hint_window_turns,
        eval_hints=settings.eval_hints, **trainer.episode_reward_options(settings))
    _, messages, prompt, inputs, dropped = episode.inputs(tokenizer, settings)
    # 초기 입력만 대조하며 기준 궤적의 행동/정답을 새 게임에 주입하지 않는다.
    with (REFERENCE_RUN/'events.jsonl').open() as stream:
        first = next(json.loads(line) for line in stream if json.loads(line)['event'] == 'step')
    if messages != first['input_messages'] or hashlib.sha256(prompt.encode()).hexdigest() != first['prompt_sha256']:
        raise ValueError('9B 초기 입력이 기준4B와 다릅니다')
    return dict(check='passed', model=MODEL_ID, revision=REVISION, snapshot=str(path),
                settings=vars(settings), reference_run=str(REFERENCE_RUN),
                initial_prompt_matches=True, input_tokens=inputs['input_ids'].shape[1],
                dropped_history_turns=dropped, model_weights_loaded=False, gpu_used=False)


def main(argv=None):
    args = parse_args(argv)
    reference = read_reference()
    path = verified_snapshot()
    settings = evaluation_settings(reference, args)
    if args.check:
        print(json.dumps(cpu_check(reference, settings, path), ensure_ascii=False, indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Slurm 할당에서 GPU를 찾을 수 없습니다')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    run_id = runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8]
    root = args.log_dir/run_id
    root.mkdir(parents=True, exist_ok=False)
    hashes = archive_sources(root, reference)
    manifest = dict(model=MODEL_ID, revision=REVISION, game=reference['game'],
        instruction=memo_instruction(), base_instruction=runner.USER_INSTRUCTION,
        settings=vars(settings), memo=reference['memo'], source_sha256=hashes,
        policy_kind='base_model', policy_origin=dict(mode='base_model', model=MODEL_ID,
            revision=REVISION, checkpoint=None, adapter_loaded=False),
        comparison_reference=dict(run=str(REFERENCE_RUN), manifest_sha256=REFERENCE_SHA256,
            model=reference['model'], revision=reference['revision'],
            settings_match=vars(settings)=={k: reference['settings'][k] for k in EVAL_KEYS}),
        mode='inference_only_escape_attempt', training_updates=0,
        model_verification_sha256=sha256(VERIFICATION), packages=runner.package_versions(),
        slurm_job_id=os.environ['SLURM_JOB_ID'], gpu=torch.cuda.get_device_name())
    (root/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('Escape attempt run:', root, flush=True)
    began, reason, results, last_step = time.monotonic(), 'error', [], {}
    def stop_handler(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    previous_handler = signal.signal(signal.SIGTERM, stop_handler)
    with (root/'events.jsonl').open('x') as stream:
        def log(event, **fields):
            if event == 'step':
                last_step.update({k: fields[k] for k in ('turn', 'key_steps', 'tools_collected',
                                                       'actual_escape', 'action')})
            stream.write(json.dumps(dict(event=event, timestamp_kst=runner.now(), **fields),
                                    ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
        log('start', **manifest)
        try:
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            base, audit = runner.load_text_model(path)
            model = freeze_base_model(base)
            generation = runner.make_generation_config(tokenizer, model, dict(
                max_new_tokens=settings.max_new_tokens, do_sample=True, temperature=settings.temperature,
                top_p=1., top_k=0, num_beams=1, repetition_penalty=1., use_cache=True))
            log('policy_ready', loading_info=audit, model=MODEL_ID, revision=REVISION,
                policy_kind='base_model', adapter_loaded=False,
                parameters=sum(p.numel() for p in model.parameters()), lora_parameter_count=0,
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                generation=generation.to_dict())
            results = trainer.evaluate(model, None, tokenizer, generation, settings, log,
                runner.REPO_DIR/'data/game1-1-easy.yaml', 'goal', episode_factory=MemoEpisode)
            reason = 'escaped' if results[0]['actual_escape'] else 'turn_limit'
        except KeyboardInterrupt:
            reason = 'interrupted'
            raise SystemExit(130)
        except Exception as error:
            log('error', error_type=type(error).__name__, message=str(error))
            raise
        finally:
            summary = dict(reason=reason, results=results, last_step=last_step,
                elapsed_seconds=time.monotonic()-began, training_updates=0,
                model=MODEL_ID, revision=REVISION, policy_kind='base_model',
                policy_origin=manifest['policy_origin'],
                comparison_reference=manifest['comparison_reference'],
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                note='동일 게임/힌트/메모 조건의 단일seed 탐색 비교. 일반 성공률이 아니다.')
            (root/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            log('end', **summary)
            signal.signal(signal.SIGTERM, previous_handler)


if __name__ == '__main__':
    main()
