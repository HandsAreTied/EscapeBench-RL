"""원본 또는 LoRA 정책으로 한 게임의 실제 탈출을 시도한다. PPO 업데이트는 수행하지 않는다."""

import argparse
import ast
import json
import os
from pathlib import Path
import random
import shutil
import signal
import time
from types import SimpleNamespace
import uuid
import hashlib

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import train_escape_ppo_qwen35 as trainer
from escape_ppo_resume import read_policy_origin, restore_adapter

runner = trainer.runner
DEFAULT_CHECKPOINT = Path('/mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_reward_dev/'
    'compare_20261124_021432_2zswkQ/loop_part1/20261124_033832_cf194a16/checkpoint_032')


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, default=DEFAULT_CHECKPOINT)
    parser.add_argument('--max_turns', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=202)
    parser.add_argument('--log_dir', type=Path,
                        default=Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_escape_goal'))
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--allow_prompt_change', action='store_true',
                        help='동결 추론에서 지시문만 바뀐 정책 비교를 명시적으로 허용')
    parser.add_argument('--memo', action='store_true', help='원래 지시문에 선택 조회 메모 추가')
    parser.add_argument('--base_model', action='store_true',
                        help='LoRA를 연결하지 않은 원본 모델 사용; checkpoint는 비교 설정 참조용')
    args = parser.parse_args(argv)
    if not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU 추론은 Slurm에서만 실행합니다')
    if not 1 <= args.max_turns <= 4000 or not 0 <= args.seed < 2**32:
        parser.error('턴 수는1~4000, seed는[0,2**32)여야 합니다')
    if args.memo and not args.allow_prompt_change:
        parser.error('--memo에는 --allow_prompt_change가 필요합니다')
    return args


def rollout_settings(settings, args):
    result = dict(settings)
    result.update(eval_seeds=[args.seed], eval_turns=8 if args.smoke else args.max_turns,
                  eval_hints=True, episode_turns=0, segment_reset_end=False)
    if args.smoke:
        result.update(hint_stuck_turns=1, hint_window_turns=1)
    if result['hint_stuck_turns'] <= 0:
        raise ValueError('탈출 시도에는 힌트가 설정된 정책을 사용합니다')
    return SimpleNamespace(**result)


def policy_origin_for_inference(checkpoint, manifest, allow_prompt_change=False):
    """프롬프트만 다른 추론을 검증한다. 학습 재개의 엄격 검사는 변경하지 않는다."""
    if not allow_prompt_change:
        return read_policy_origin(checkpoint, manifest)
    checkpoint = Path(checkpoint).resolve(strict=True)
    parent = json.loads((checkpoint.parent / 'manifest.json').read_text())
    name = 'play_escape_qwen35.py'
    previous_source = (checkpoint.parent / 'source' / name).read_bytes()
    current_source = (runner.PROJECT_DIR / name).read_bytes()
    for source, expected in ((previous_source, parent['source_sha256'][name]),
                             (current_source, manifest['source_sha256'][name])):
        if hashlib.sha256(source).hexdigest() != expected:
            raise ValueError('프롬프트 비교 소스 해시 불일치')

    def without_instructions(source, expected_instruction):
        tree = ast.parse(source)
        kept, instructions = [], {}
        for node in tree.body:
            if (isinstance(node, ast.Assign) and len(node.targets) == 1
                    and isinstance(node.targets[0], ast.Name)
                    and node.targets[0].id in ('USER_INSTRUCTION', 'USER_INSTRECTION_REGACY')):
                value = ast.literal_eval(node.value)
                if not isinstance(value, str):
                    raise ValueError('지시문은 문자열 상수여야 합니다')
                instructions[node.targets[0].id] = value
            else:
                kept.append(node)
        if instructions.get('USER_INSTRUCTION') != expected_instruction:
            raise ValueError('소스와 manifest의 지시문이 다릅니다')
        tree.body = kept
        return ast.dump(tree, include_attributes=False)

    if (without_instructions(previous_source, parent['instruction']) !=
            without_instructions(current_source, manifest['instruction'])):
        raise ValueError('프롬프트 외 실행기 변경은 이 비교 옵션으로 허용하지 않습니다')
    # 검증된 두 필드만 부모 값으로 대조하고 나머지 환경/모델 검사는 그대로 적용한다.
    checked = dict(manifest, instruction=parent['instruction'],
                   source_sha256={**manifest['source_sha256'], name: parent['source_sha256'][name]})
    origin = read_policy_origin(checkpoint, checked)
    origin['prompt_comparison'] = dict(
        allowed=True, changed=parent['instruction'] != manifest['instruction'],
        parent_instruction=parent['instruction'], current_instruction=manifest['instruction'],
        parent_runner_sha256=parent['source_sha256'][name],
        current_runner_sha256=manifest['source_sha256'][name],
        non_prompt_runner_ast_equal=True)
    return origin


def prepare_inference_policy(base, settings, checkpoint, base_model=False):
    """원본 비교에서는 어댑터 생성·복원을 모두 건너뛰고 원본 객체를 그대로 쓴다."""
    if base_model:
        if hasattr(base, 'peft_config') or any('lora_' in name for name, _ in base.named_parameters()):
            raise ValueError('원본 모델 비교에 LoRA가 이미 연결돼 있습니다')
        model, targets = base, []
    else:
        model, targets = trainer.attach_lora(base, settings.lora_rank)
        restore_adapter(model, checkpoint)
    model.requires_grad_(False)
    model.eval()
    return model, targets


def main(argv=None):
    args = parse_args(argv)
    if not torch.cuda.is_available():
        raise RuntimeError('Slurm 할당에서 GPU를 찾을 수 없습니다')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    parent = json.loads((args.checkpoint.parent / 'manifest.json').read_text())
    if args.memo and runner.USER_INSTRUCTION != parent['instruction']:
        raise ValueError('메모 비교는 부모 정책의 원래 지시문을 기준으로 합니다')
    settings = rollout_settings(parent['settings'], args)
    game_path = runner.REPO_DIR / 'data/game1-1-easy.yaml'
    run_id = runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8]
    root = args.log_dir / run_id
    root.mkdir(parents=True, exist_ok=False)
    hashes = trainer.archive_sources(root, game_path)
    extra_sources = ['play_escape_qwen35_goal.py', 'run_escape_qwen35_goal.sh',
                     'test_escape_qwen35_goal.py', 'ESCAPE_GOAL.md']
    if args.memo:
        extra_sources += ['escape_observation_memo.py', 'test_escape_observation_memo.py', 'ESCAPE_MEMO.md']
    for name in extra_sources:
        path = runner.PROJECT_DIR / name
        shutil.copy2(path, root / 'source' / name)
        hashes[name] = hashlib.sha256(path.read_bytes()).hexdigest()
    manifest = dict(model=runner.MODEL_ID, revision=runner.REVISION, game='game1-1-easy',
                    instruction=runner.USER_INSTRUCTION, source_sha256=hashes,
                    settings=vars(settings), slurm_job_id=os.environ['SLURM_JOB_ID'],
                    gpu=torch.cuda.get_device_name(), mode='inference_only_escape_attempt',
                    selected_on_previous_evaluation=not args.base_model, smoke=args.smoke,
                    policy_kind='base_model' if args.base_model else 'lora_checkpoint')
    reference = policy_origin_for_inference(
        args.checkpoint, manifest, args.allow_prompt_change)
    if args.base_model:
        # 어댑터 파일은 비교 출처/설정 검증에만 참조하며 모델에는 로드하지 않는다.
        manifest['comparison_reference'] = reference
        manifest['policy_origin'] = dict(mode='base_model', model=runner.MODEL_ID,
            revision=runner.REVISION, checkpoint=None, adapter_loaded=False,
            prompt_comparison=dict(reference.get('prompt_comparison', {})))
    else:
        manifest['policy_origin'] = reference
    episode_factory = None
    if args.memo:
        from escape_observation_memo import MemoEpisode, memo_instruction, PAGE_TOKENS
        episode_factory = MemoEpisode
        manifest['base_instruction'] = manifest['instruction']
        manifest['instruction'] = memo_instruction()
        manifest['memo'] = dict(enabled=True, query_turn_cost=1, query_reward=0,
                                page_tokens=PAGE_TOKENS, recording='observed_scene_and_tool_text_only',
                                exposure='query_feedback_in_recent_history',
                                paging='newest_changed_first; next_page_per_query; reset_on_new_record',
                                hint_clock='queries_count_as_stalled_turns')
        comparison = manifest['policy_origin']['prompt_comparison']
        comparison.update(changed=True, current_instruction=manifest['instruction'],
                          source_instruction=manifest['base_instruction'],
                          runtime_extension='escape_observation_memo.MemoEpisode')
    (root / 'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    print('Escape attempt run:', root, flush=True)
    began, reason, results = time.monotonic(), 'error', []
    def stop_handler(signum, frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    signal.signal(signal.SIGTERM, stop_handler)
    with (root / 'events.jsonl').open('x') as stream:
        def log(event, **fields):
            stream.write(json.dumps(dict(event=event, timestamp_kst=runner.now(), **fields),
                                    ensure_ascii=False, allow_nan=False) + '\n')
            stream.flush()
        log('start', **manifest)
        try:
            path = snapshot_download(repo_id=runner.MODEL_ID, revision=runner.REVISION,
                                     cache_dir=runner.CACHE_DIR, local_files_only=True)
            tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
            base, audit = runner.load_text_model(path)
            model, targets = prepare_inference_policy(base, settings, args.checkpoint, args.base_model)
            generation = runner.make_generation_config(tokenizer, base, dict(
                max_new_tokens=settings.max_new_tokens, do_sample=True, temperature=settings.temperature,
                top_p=1., top_k=0, num_beams=1, repetition_penalty=1., use_cache=True))
            log('policy_ready', loading_info=audit, lora_targets=targets,
                policy_kind=manifest['policy_kind'], adapter_loaded=not args.base_model,
                lora_parameter_count=sum(p.numel() for n, p in model.named_parameters() if 'lora_' in n),
                trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),
                generation=generation.to_dict())
            # 실제 탈출에서 멈추며 중간에 에피소드를 초기화하지 않는다.
            results = trainer.evaluate(model, None, tokenizer, generation, settings, log, game_path, 'goal',
                                       episode_factory=episode_factory)
            reason = 'escaped' if results[0]['actual_escape'] else 'turn_limit'
        except KeyboardInterrupt:
            reason = 'interrupted'
            raise SystemExit(130)
        except Exception as error:
            log('error', error_type=type(error).__name__, message=str(error))
            raise
        finally:
            summary = dict(reason=reason, results=results, elapsed_seconds=time.monotonic() - began,
                           training_updates=0, policy_kind=manifest['policy_kind'],
                           policy_origin=manifest['policy_origin'],
                           peak_gpu_allocated_gib=torch.cuda.max_memory_allocated() / 2**30,
                           note='선택된 게임/seed/설정의 힌트 보조 정책 비교. 독립 성능 평가가 아니다.')
            (root / 'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            log('end', **summary)


if __name__ == '__main__':
    main()
