from collections import Counter
from datetime import datetime, timezone, timedelta
from pathlib import Path
import argparse
import hashlib
import json
import os
import re
import socket
import sys
import time
import uuid

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    GenerationConfig,
)

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR / "EscapeBench"
sys.path.insert(0, str(REPO_DIR / "src"))

from env import global_vars
from env.graph import Graph


# 한국 시간대
KST = timezone(timedelta(hours=9))

# 다운로드한 모델의 버전과 저장 위치
MODEL_ID = "Qwen/Qwen2.5-1.5B-Instruct"
REVISION = "989aa7980e4cf806f80c7fef2b1adb7bc71aa306"
CACHE_DIR = "/home/jaehyun/.cache/huggingface/hub"

# NAS 로그 저장 위치
LOG_DIR = Path("/mnt/nas/jaehyun/RL_Project/logs/llm")

# 생성 및 문맥 제한
MAX_NEW_TOKENS = 64
CONTEXT_LIMIT = 8192

# 이전 실행과 동일한 시스템 프롬프트
SYSTEM_PROMPT = """You are playing a text-based room escape game.
Your goal is to solve puzzles and escape.

Each turn, you receive the current scene, available targets,
tools in your bag, and the result of your previous action.

Output exactly ONE command and nothing else.
Do not explain your reasoning. Do not use Markdown or code fences.

Allowed command formats:
click(ITEM_NUMBER)
move(SCENE_NUMBER)
apply(BAG_TOOL_NUMBER, SCENE_ITEM_NUMBER)
input(TEXT, SCENE_ITEM_NUMBER)
craft(BAG_TOOL_NUMBER, BAG_TOOL_NUMBER)

Examples of syntax only:
click(1)
move(4)
apply(1, 2)
input(red, 3)
craft(1, 2)

Use the numbers in the CURRENT observation.
Numbers can change after every action.
Scene item numbers and bag tool numbers are separate.
Use click to collect a visible tool.
Use move to enter a listed nearby scene.
Learn from feedback and avoid repeating actions that do nothing.
"""

# 명령 전체의 문법만 검사한다.
ACTION_PATTERN = re.compile(
    r"(?:"
    r"(?:click|move)\(\s*[0-9]+\s*\)"
    r"|(?:apply|craft)\(\s*[0-9]+\s*,\s*[0-9]+\s*\)"
    r"|input\([^,()\r\n]+,\s*[0-9]+\s*\)"
    r")"
)


def now():
    return datetime.now(KST).isoformat()


def audit_action_targets(action, scene_targets, bag_targets):
    """현재 관찰의 대상 목록을 기준으로 오류를 분류한다."""
    command, remainder = action.split("(", 1)
    args = [part.strip() for part in remainder[:-1].split(",")]

    if command == "move":
        checks = [("scene", int(args[0]), {"scene"})]
    elif command == "click":
        checks = [("scene", int(args[0]), {"item", "tool"})]
    elif command == "input":
        checks = [("scene", int(args[1]), {"item"})]
    elif command == "apply":
        checks = [
            ("bag", int(args[0]), {"tool"}),
            ("scene", int(args[1]), {"item"}),
        ]
    else:
        # 형식 검사를 통과한 나머지 명령은 craft이다.
        checks = [
            ("bag", int(args[0]), {"tool"}),
            ("bag", int(args[1]), {"tool"}),
        ]

    targets = []
    errors = []

    for source, index, allowed_types in checks:
        table = scene_targets if source == "scene" else bag_targets
        target = table.get(index)

        targets.append({
            "source": source,
            "index": index,
            "type": target[0] if target else None,
            "name": target[-1] if target else None,
        })

        if target is None:
            errors.append(
                f"{source} target {index} is not listed."
            )
        elif target[0] not in allowed_types:
            errors.append(
                f"{source} target {index} has type {target[0]}, "
                f"which is incompatible with {command}."
            )

    return targets, errors


def classify_action(
    format_valid,
    target_errors,
    feedback,
    game_end_detected,
    key_delta,
    tool_delta,
    moved,
):
    """오류 유형과 행동 결과를 구분한다."""
    engine_error = feedback.startswith(
        "Error raised during reaction:"
    )

    # 대상 오류로 설명되는 엔진 오류는 target_error로 분류한다.
    if not format_valid:
        error_type = "format_error"
    elif target_errors:
        error_type = "target_error"
    elif engine_error:
        error_type = "engine_error"
    else:
        error_type = None

    if error_type:
        outcome = error_type
    elif game_end_detected:
        outcome = "game_end"
    elif key_delta > 0 or tool_delta > 0:
        outcome = "progress"
    elif moved:
        outcome = "move"
    elif "nothing happens" in feedback.lower():
        outcome = "no_effect"
    else:
        outcome = "unclassified"

    return error_type, outcome, engine_error


def experiment_settings(condition):
    """조건별 변경점을 고정해 비교 설정이 섞이지 않게 한다."""
    system_prompt = SYSTEM_PROMPT
    if condition in {"B", "D"}:
        start = system_prompt.index("Examples of syntax only:")
        end = system_prompt.index("Use the numbers in the CURRENT observation.")
        system_prompt = system_prompt[:start] + system_prompt[end:]
    generation = {
        "max_new_tokens": MAX_NEW_TOKENS,
        "do_sample": condition in {"C", "D"},
        "num_beams": 1,
        "repetition_penalty": 1.0,
        "use_cache": True,
    }
    if generation["do_sample"]:
        generation.update(temperature=0.7, top_p=0.9, top_k=0)
    return system_prompt, generation


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--game", default="game1-1-easy")
    parser.add_argument("--max_turns", type=int, default=30)
    parser.add_argument("--condition", choices=["A", "B", "C", "D"], default="A")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--log_dir", type=Path, default=LOG_DIR)
    parser.add_argument("--dry_run", action="store_true",
                        help="모델 실행과 파일 생성 없이 설정을 출력한다.")
    args = parser.parse_args()

    if args.max_turns < 1:
        parser.error("--max_turns must be at least 1")

    game_path = REPO_DIR / "data" / f"{args.game}.yaml"
    if not game_path.is_file():
        raise FileNotFoundError(f"Game file not found: {game_path}")

    if not 0 <= args.seed < 2**32:
        parser.error("--seed must be between 0 and 2**32 - 1")

    system_prompt, generation_options = experiment_settings(args.condition)
    if args.dry_run:
        print(json.dumps({
            "condition": args.condition,
            "seed": args.seed,
            "game": args.game,
            "max_turns": args.max_turns,
            "context_limit": CONTEXT_LIMIT,
            "system_prompt": system_prompt,
            "generation": generation_options,
            "log_dir": str(args.log_dir),
        }, ensure_ascii=False, indent=2))
        return

    # 실행마다 고유한 로그 파일을 생성한다.
    args.log_dir.mkdir(parents=True, exist_ok=True)
    run_id = (
        datetime.now(KST).strftime("%Y%m%d_%H%M%S")
        + "_"
        + uuid.uuid4().hex[:8]
    )
    log_path = args.log_dir / f"{run_id}.jsonl"

    turns = 0
    format_errors = 0
    outcome_counts = Counter()
    game_end_detected = False
    end_reason = "unknown"
    started_at = time.monotonic()

    with log_path.open("x", encoding="utf-8") as log_file:

        def write_log(event, **fields):
            record = {
                "timestamp_kst": now(),
                "run_id": run_id,
                "event": event,
                **fields,
            }
            log_file.write(
                json.dumps(record, ensure_ascii=False) + "\n"
            )
            log_file.flush()

        write_log(
            "start",
            log_schema="llm_action_audit_v1",
            game=args.game,
            game_sha256=hashlib.sha256(
                game_path.read_bytes()
            ).hexdigest(),
            player="llm",
            model=MODEL_ID,
            model_revision=REVISION,
            node=socket.gethostname(),
            torch_version=torch.__version__,
            transformers_version=transformers.__version__,
            seed=args.seed,
            condition=args.condition,
            source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            slurm_job_id=os.environ.get("SLURM_JOB_ID"),
            generation_options=generation_options,
            max_turns=args.max_turns,
            max_new_tokens=MAX_NEW_TOKENS,
            context_limit=CONTEXT_LIMIT,
            do_sample=generation_options["do_sample"],
            system_prompt=system_prompt,
        )

        print(f"Game: {args.game}")
        print(f"Model: {MODEL_ID}")
        print(f"Log file: {log_path}")

        try:
            if not torch.cuda.is_available():
                raise RuntimeError(
                    "GPU unavailable. Run this script through Slurm."
                )

            torch.manual_seed(args.seed)
            torch.set_num_threads(2)
            print("GPU:", torch.cuda.get_device_name(0))

            # 이미 다운로드한 파일만 사용한다.
            model_path = snapshot_download(
                repo_id=MODEL_ID,
                revision=REVISION,
                cache_dir=CACHE_DIR,
                local_files_only=True,
            )

            tokenizer = AutoTokenizer.from_pretrained(
                model_path,
                local_files_only=True,
            )

            print("Loading model...")
            model = AutoModelForCausalLM.from_pretrained(
                model_path,
                dtype=torch.bfloat16,
                attn_implementation="sdpa",
                local_files_only=True,
            ).to("cuda")
            model.eval()

            # 기존 모델의 샘플링 설정 대신 새 생성 설정을 사용한다.
            generation_config = GenerationConfig(
                **generation_options,
                eos_token_id=model.generation_config.eos_token_id,
                pad_token_id=tokenizer.eos_token_id,
            )

            write_log("generation_config", settings=generation_config.to_dict())

            global_vars.reset_global_vars()
            game = Graph(str(game_path), use_index=True)

            messages = [
                {"role": "system", "content": system_prompt}
            ]
            previous_feedback = "The game has just started."
            end_reason = "max_turns"

            for turn in range(args.max_turns):
                observation = game.describe()
                scene_before = game.current_scene

                messages.append({
                    "role": "user",
                    "content": (
                        f"Previous action result:\n{previous_feedback}\n\n"
                        f"Current observation:\n{observation}\n\n"
                        "Output one command using the current numbers."
                    ),
                })

                # 문맥 제한을 넘으면 오래된 관찰·응답 쌍을 제거한다.
                # 시스템 지시와 현재 관찰은 유지한다.
                dropped_history_turns = 0

                while True:
                    prompt = tokenizer.apply_chat_template(
                        messages,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    inputs = tokenizer(
                        prompt,
                        return_tensors="pt",
                        add_special_tokens=False,
                    )
                    input_tokens = inputs["input_ids"].shape[1]

                    if input_tokens + MAX_NEW_TOKENS <= CONTEXT_LIMIT:
                        break

                    if len(messages) <= 2:
                        raise RuntimeError(
                            "Current observation exceeds context limit."
                        )

                    del messages[1:3]
                    dropped_history_turns += 1

                inputs = inputs.to("cuda")

                generation_started = time.monotonic()
                with torch.inference_mode():
                    outputs = model.generate(
                        **inputs,
                        generation_config=generation_config,
                    )

                generated_ids = outputs[0, input_tokens:]
                raw_output = tokenizer.decode(
                    generated_ids,
                    skip_special_tokens=True,
                )
                generation_seconds = (
                    time.monotonic() - generation_started
                )

                action = raw_output.strip()
                format_valid = (
                    ACTION_PATTERN.fullmatch(action) is not None
                )

                # 행동 실행 전의 카운터와 대상 목록을 저장한다.
                keys_before = global_vars.count.key_steps
                tools_before = global_vars.count.tool_collected

                scene_targets = dict(game.action_cache)
                bag_targets = {
                    index: ("tool", name)
                    for index, name in enumerate(
                        global_vars.bag.tools, start=1
                    )
                }

                action_targets = []
                target_errors = []

                if format_valid:
                    action_targets, target_errors = audit_action_targets(
                        action,
                        scene_targets,
                        bag_targets,
                    )

                    # 분류는 관찰용이며 명령을 차단하거나 수정하지 않는다.
                    # 기존 엔진의 피드백을 그대로 받는다.
                    feedback = game.react(action)
                else:
                    format_errors += 1
                    feedback = (
                        "Invalid command format. Nothing happened. "
                        "Output exactly one allowed command, "
                        "with no explanation or Markdown."
                    )

                key_delta = (
                    global_vars.count.key_steps - keys_before
                )
                tool_delta = (
                    global_vars.count.tool_collected - tools_before
                )
                moved = game.current_scene != scene_before

                # 현재는 원본의 환경 응답 기반 종료 판정을 사용한다.
                game_end_detected = (
                    format_valid and "game end" in feedback.lower()
                )

                error_type, outcome, engine_error = classify_action(
                    format_valid=format_valid,
                    target_errors=target_errors,
                    feedback=feedback,
                    game_end_detected=game_end_detected,
                    key_delta=key_delta,
                    tool_delta=tool_delta,
                    moved=moved,
                )

                write_log(
                    "step",
                    turn=turn,
                    scene_before=scene_before,
                    observation=observation,
                    input_messages=messages,
                    input_tokens=input_tokens,
                    dropped_history_turns=dropped_history_turns,
                    raw_output=raw_output,
                    action=action if format_valid else None,
                    format_valid=format_valid,
                    action_targets=action_targets,
                    target_errors=target_errors,
                    error_type=error_type,
                    action_outcome=outcome,
                    engine_error=engine_error,
                    feedback=feedback,
                    scene_after=game.current_scene,
                    key_steps=global_vars.count.key_steps,
                    tools_collected=global_vars.count.tool_collected,
                    key_steps_delta=key_delta,
                    tools_collected_delta=tool_delta,
                    generated_tokens=generated_ids.numel(),
                    generation_seconds=round(generation_seconds, 3),
                    game_end_detected=game_end_detected,
                )

                turns += 1
                outcome_counts[outcome] += 1

                print(f"\n--- Turn {turn} | {scene_before} ---")
                print("Qwen:", action)
                print("Environment:", feedback)
                print("Outcome:", outcome)
                if target_errors:
                    print("Target errors:", target_errors)
                print(
                    "Progress:",
                    f"key_steps={global_vars.count.key_steps},",
                    f"tools_collected={global_vars.count.tool_collected}",
                )

                # 모델에는 생성 원문과 기존 피드백만 전달한다.
                messages.append({
                    "role": "assistant",
                    "content": raw_output,
                })
                previous_feedback = feedback

                if game_end_detected:
                    end_reason = "game_end_detected"
                    break

        except KeyboardInterrupt:
            end_reason = "keyboard_interrupt"
            print("\nStopped.")
            raise

        except Exception as exc:
            end_reason = "error"
            write_log(
                "error",
                error_type=type(exc).__name__,
                message=str(exc),
            )
            raise

        finally:
            write_log(
                "end",
                turns=turns,
                reason=end_reason,
                format_errors=format_errors,
                action_outcome_counts=dict(outcome_counts),
                game_end_detected=game_end_detected,
                elapsed_seconds=round(
                    time.monotonic() - started_at, 3
                ),
            )
            print(f"\nFinished: {end_reason}")
            print(
                "Outcome counts:",
                json.dumps(dict(outcome_counts), ensure_ascii=False),
            )
            print(f"Log saved: {log_path}")


if __name__ == "__main__":
    main()