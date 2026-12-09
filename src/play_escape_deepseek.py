"""DeepSeek-R1-Distill 전용 EscapeBench 실행기. GPU 실행은 Slurm에서만 허용한다."""

import argparse
from collections import Counter
from datetime import datetime, timezone, timedelta
import hashlib
import json
import os
from pathlib import Path
import re
import socket
import sys
import time
import uuid

import torch
import transformers
from huggingface_hub import snapshot_download
from transformers import AutoModelForCausalLM, AutoTokenizer, GenerationConfig

PROJECT_DIR = Path(__file__).resolve().parent
REPO_DIR = PROJECT_DIR / "EscapeBench"
sys.path.insert(0, str(REPO_DIR / "src"))
from env import global_vars
from env.graph import Graph

KST = timezone(timedelta(hours=9))
MODEL_ID = "deepseek-ai/DeepSeek-R1-Distill-Qwen-1.5B"
REVISION = "ad9f0ae0864d7fbcd1cd905e3c6c5b069cc8b562"
CACHE_DIR = "/home/jaehyun/.cache/huggingface/hub"
LOG_DIR = Path("/mnt/nas/jaehyun/RL_Project/logs/llm/deepseek")

# 특정 퍼즐의 해법 없이 목표와 조작 의미만 설명한다.
USER_INSTRUCTION = """You are playing a text-based room escape game.
Your goal is to solve puzzles and escape.
You receive the current scene, available targets, tools in your bag,
and a history of actions and environment feedback.

Available commands:
click(ITEM_NUMBER): Examine or interact with a listed scene item, or collect a visible tool.
move(SCENE_NUMBER): Move to a listed nearby scene.
apply(BAG_TOOL_NUMBER, SCENE_ITEM_NUMBER): Use a tool in your bag on a scene item.
input(TEXT, SCENE_ITEM_NUMBER): Submit a string to a scene item that accepts input.
craft(BAG_TOOL_NUMBER, BAG_TOOL_NUMBER): Combine two tools in your bag.

Use the numbers in the CURRENT observation. Numbers can change after each action.
Scene numbers and bag numbers are separate. Only use listed targets.
Learn from environment feedback and avoid repeating actions that do nothing.
Reason about your next action within the thinking section.
After closing the thinking section with </think>, output exactly one line:
Action: COMMAND
Replace COMMAND with one of the commands above using actual arguments.
Do not put explanations, Markdown, or multiple actions in the final answer.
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



def parse_action(output, truncated=False):
    """입력에서 연 추론 구간을 닫은 뒤의 단일 최종 행동만 허용한다."""
    # 프롬프트가 이미 <think>를 열었으므로 생성에 여는 태그가 없어도 된다.
    result = {"reasoning": "", "final_answer": "", "action": None,
              "parse_error": None}
    text = output.strip()
    if text.startswith("<think>"):
        text = text[len("<think>"):].lstrip()
    if text.count("</think>") != 1 or "<think>" in text:
        result["parse_error"] = "invalid_thinking_boundary"
    else:
        reasoning, final = text.split("</think>", 1)
        result.update(reasoning=reasoning.strip(), final_answer=final.strip())
        candidate = final.strip()
        if candidate.startswith("Action:"):
            candidate = candidate[len("Action:"):].strip()
        # 명령 이름만 소문자로 바꾸고 input 문자열과 인자는 그대로 보존한다.
        candidate = re.sub(r"^[A-Za-z]+(?=\()", lambda match: match.group(0).lower(), candidate)
        if "\n" in candidate or "\r" in candidate or not ACTION_PATTERN.fullmatch(candidate):
            result["parse_error"] = "invalid_final_action"
        else:
            result["action"] = candidate
    # 한도에 걸린 출력은 완성된 행동처럼 보여도 실행하지 않는다.
    if truncated:
        result.update(action=None, parse_error="generation_truncated")
    return result


def prepare_inputs(tokenizer, observation, history, memory, context_limit, max_new_tokens):
    """목표·현재 관찰을 유지하고 오래된 행동 이력부터 줄인다."""
    retained = list(history[-memory:]) if memory else []
    dropped = len(history) - len(retained)
    while True:
        history_text = json.dumps(retained, ensure_ascii=False, indent=2)
        content = (USER_INSTRUCTION + "\nRecent action history:\n" + history_text
                   + "\n\nCurrent observation:\n" + observation)
        messages = [{"role": "user", "content": content}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True,
        )
        # 이 고정 리비전의 템플릿은 접미사에 실제 개행 대신 문자 \n을 쓴다.
        if prompt.endswith("<think>\\n"):
            prompt = prompt[:-2] + "\n"
        if not prompt.endswith("<think>\n"):
            raise ValueError("R1 template must end with <think> followed by a newline")
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        if inputs["input_ids"].shape[1] + max_new_tokens <= context_limit:
            return messages, prompt, inputs, dropped
        if not retained:
            raise ValueError("Current observation and instructions exceed the context budget")
        retained.pop(0)
        dropped += 1


def react_to_output(game, output, truncated=False):
    """최종 행동 추출과 실제 환경 호출을 함께 처리한다."""
    parsed = parse_action(output, truncated)
    action = parsed["action"]
    format_valid = action is not None
    keys_before = global_vars.count.key_steps
    tools_before = global_vars.count.tool_collected
    scene_before = game.current_scene
    targets, errors = [], []
    if format_valid:
        bag_targets = {i: ("tool", name) for i, name in
                       enumerate(global_vars.bag.tools, start=1)}
        targets, errors = audit_action_targets(action, dict(game.action_cache), bag_targets)
        # 감사는 기록만 한다. 문법이 맞는 행동은 원래 환경으로 전달한다.
        feedback = game.react(action)
    else:
        feedback = ("No action was executed. Finish the thinking section with </think>, "
                    "then output one line: Action: COMMAND. "
                    "Keep your reasoning short enough to finish within the output limit.")
    key_delta = global_vars.count.key_steps - keys_before
    tool_delta = global_vars.count.tool_collected - tools_before
    game_end = format_valid and "game end" in feedback.lower()
    error_type, outcome, engine_error = classify_action(
        format_valid, errors, feedback, game_end, key_delta, tool_delta,
        game.current_scene != scene_before,
    )
    return {
        **parsed, "format_valid": format_valid, "action_targets": targets,
        "target_errors": errors, "error_type": error_type,
        "action_outcome": outcome, "engine_error": engine_error,
        "feedback": feedback, "scene_before": scene_before,
        "scene_after": game.current_scene, "key_steps": global_vars.count.key_steps,
        "tools_collected": global_vars.count.tool_collected,
        "key_steps_delta": key_delta, "tools_collected_delta": tool_delta,
        # 종료 문구 탐지이며 독립적으로 검증한 실제 탈출 지표가 아니다.
        "game_end_detected": game_end,
    }


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--game", default="game1-1-easy")
    parser.add_argument("--max_turns", type=int, default=200)
    parser.add_argument("--max_new_tokens", type=int, default=2048)
    parser.add_argument("--context_limit", type=int, default=8192)
    parser.add_argument("--memory", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.6)
    parser.add_argument("--top_p", type=float, default=0.95)
    parser.add_argument("--log_dir", type=Path, default=LOG_DIR)
    parser.add_argument("--dry_run", action="store_true",
                        help="로컬 토크나이저와 첫 관찰만 확인한다. 모델·GPU·로그 파일은 사용하지 않는다.")
    args = parser.parse_args(argv)
    if args.max_turns < 1 or args.memory < 0 or not 0 <= args.seed < 2**32:
        parser.error("max_turns >= 1, memory >= 0, 0 <= seed < 2**32 required")
    if not 0 < args.max_new_tokens < args.context_limit <= 16384:
        parser.error("0 < max_new_tokens < context_limit <= 16384 required")
    if not 0 < args.temperature <= 2 or not 0 < args.top_p <= 1:
        parser.error("0 < temperature <= 2 and 0 < top_p <= 1 required")
    game_path = REPO_DIR / "data" / f"{args.game}.yaml"
    if game_path.parent.resolve() != (REPO_DIR / "data").resolve() or not game_path.is_file():
        parser.error("Unknown game name")
    if not args.dry_run and not os.environ.get("SLURM_JOB_ID"):
        parser.error("GPU inference must be run through Slurm. Use --dry_run for CPU checks.")
    return args


def main(argv=None):
    args = parse_args(argv)
    game_path = REPO_DIR / "data" / f"{args.game}.yaml"
    model_path = snapshot_download(repo_id=MODEL_ID, revision=REVISION,
                                   cache_dir=CACHE_DIR, local_files_only=True)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    global_vars.reset_global_vars()
    game = Graph(str(game_path), use_index=True)
    observation = game.describe()
    messages, prompt, inputs, dropped = prepare_inputs(
        tokenizer, observation, [], args.memory, args.context_limit, args.max_new_tokens,
    )
    generation_options = dict(max_new_tokens=args.max_new_tokens, do_sample=True,
                              temperature=args.temperature, top_p=args.top_p, top_k=0,
                              num_beams=1, repetition_penalty=1.0, use_cache=True)
    settings = dict(model=MODEL_ID, model_revision=REVISION, model_path=str(model_path),
                    game=args.game, seed=args.seed, max_turns=args.max_turns,
                    memory=args.memory, context_limit=args.context_limit,
                    generation_options=generation_options, user_instruction=USER_INSTRUCTION,
                    log_dir=str(args.log_dir), generation_prefix="<think>\n",
                    history_policy="position, extracted action or parse error, environment feedback")
    if args.dry_run:
        print(json.dumps({**settings, "input_messages": messages,
                          "input_tokens": inputs["input_ids"].shape[1],
                          "prompt_suffix": prompt[-40:]}, ensure_ascii=False, indent=2))
        return

    args.log_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(KST).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    log_path = args.log_dir / f"{run_id}.jsonl"
    turns, format_errors, truncated_turns = 0, 0, 0
    outcome_counts = Counter()
    game_end_detected = False
    reason = "error"
    started = time.monotonic()
    history = []
    with log_path.open("x", encoding="utf-8") as log_file:
        def write_log(event, **fields):
            log_file.write(json.dumps(dict(timestamp_kst=now(), run_id=run_id,
                                          event=event, **fields), ensure_ascii=False) + "\n")
            log_file.flush()

        write_log("start", **settings, log_schema="deepseek_action_audit_v1",
                  player="llm", node=socket.gethostname(),
                  slurm_job_id=os.environ.get("SLURM_JOB_ID"),
                  source_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
                  game_sha256=hashlib.sha256(game_path.read_bytes()).hexdigest(),
                  tokenizer_config_sha256=hashlib.sha256(
                      (Path(model_path) / "tokenizer_config.json").read_bytes()).hexdigest(),
                  torch_version=torch.__version__, transformers_version=transformers.__version__)
        print(f"Model: {MODEL_ID}\nGame: {args.game}\nLog file: {log_path}", flush=True)
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("GPU unavailable in this Slurm allocation")
            torch.manual_seed(args.seed)
            torch.set_num_threads(2)
            print("GPU:", torch.cuda.get_device_name(0), flush=True)
            model = AutoModelForCausalLM.from_pretrained(
                model_path, dtype=torch.bfloat16, attn_implementation="sdpa",
                local_files_only=True,
            ).to("cuda")
            model.eval()
            eos = model.generation_config.eos_token_id
            if eos is None:
                eos = tokenizer.eos_token_id
            eos_ids = set(eos if isinstance(eos, list) else [eos])
            generation_config = GenerationConfig(**generation_options,
                                                  eos_token_id=eos, pad_token_id=tokenizer.eos_token_id)
            write_log("generation_config", settings=generation_config.to_dict())
            reason = "max_turns"
            for turn in range(args.max_turns):
                observation = game.describe()
                messages, prompt, inputs, dropped = prepare_inputs(
                    tokenizer, observation, history, args.memory, args.context_limit, args.max_new_tokens,
                )
                input_tokens = inputs["input_ids"].shape[1]
                inputs = inputs.to("cuda")
                tick = time.monotonic()
                with torch.inference_mode():
                    outputs = model.generate(**inputs, generation_config=generation_config)
                token_ids = outputs[0, input_tokens:].tolist()
                seconds = time.monotonic() - tick
                stopped_on_eos = bool(token_ids) and token_ids[-1] in eos_ids
                truncated = len(token_ids) >= args.max_new_tokens and not stopped_on_eos
                raw_output = tokenizer.decode(token_ids, skip_special_tokens=False)
                # 마지막 EOS만 제거하고 추론 태그와 나머지 생성 내용은 유지한다.
                answer_ids = token_ids[:-1] if stopped_on_eos else token_ids
                output = tokenizer.decode(answer_ids, skip_special_tokens=False)
                result = react_to_output(game, output, truncated)
                game_end_detected = result["game_end_detected"]
                write_log("step", turn=turn, observation=observation, input_messages=messages,
                          input_tokens=input_tokens, dropped_history_turns=dropped,
                          prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                          raw_output=raw_output, output_without_eos=output,
                          generated_tokens=len(token_ids), generation_seconds=round(seconds, 3),
                          stopped_on_eos=stopped_on_eos, generation_truncated=truncated, **result)
                turns += 1
                format_errors += not result["format_valid"]
                truncated_turns += truncated
                outcome_counts[result["action_outcome"]] += 1
                print(f"Turn {turn} | {result['scene_before']} | {result['action']} | "
                      f"{result['action_outcome']} | tokens={len(token_ids)} | {seconds:.2f}s", flush=True)
                print("Environment:", result["feedback"], flush=True)
                if result["parse_error"]:
                    print("Parse error:", result["parse_error"], flush=True)
                # 다음 턴에는 추론 원문이나 감사용 숨겨진 상태를 넣지 않는다.
                history.append(dict(position=result["scene_before"],
                                    action=result["action"], parse_error=result["parse_error"],
                                    feedback=result["feedback"]))
                if game_end_detected:
                    reason = "game_end_detected"
                    break
        except KeyboardInterrupt:
            reason = "keyboard_interrupt"
            raise
        except Exception as exc:
            reason = "error"
            write_log("error", error_type=type(exc).__name__, message=str(exc))
            raise
        finally:
            write_log("end", turns=turns, reason=reason, format_errors=format_errors,
                      truncated_turns=truncated_turns, action_outcome_counts=dict(outcome_counts),
                      game_end_detected=game_end_detected,
                      elapsed_seconds=round(time.monotonic() - started, 3))
            print(f"Finished: {reason}\nLog saved: {log_path}", flush=True)


if __name__ == "__main__":
    main()
