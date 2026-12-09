"""Qwen3.5-4B 학습 전 EscapeBench 실행기. GPU 실행은 Slurm에서만 허용한다."""

import argparse
from collections import Counter
from datetime import datetime
import hashlib
from importlib import metadata
import json
import os
from pathlib import Path
import random
import re
import signal
import socket
import time
import uuid

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer, GenerationConfig, Qwen3_5Config, Qwen3_5ForCausalLM

# 기존 환경 감사 함수를 재사용하며 기존 실행기의 설정과 파서는 변경하지 않는다.
from play_escape_deepseek import (
    ACTION_PATTERN, CACHE_DIR, Graph, KST, PROJECT_DIR, REPO_DIR,
    audit_action_targets, classify_action, global_vars, now,
)
from escape_rewards import actual_escape

MODEL_ID = "Qwen/Qwen3.5-4B"
REVISION = "851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a"
LOG_DIR = Path("/mnt/nas/jaehyun/RL_Project/logs/llm/qwen35")

# 사용자가 지정한 이름으로 이전 문구를 그대로 보존한다(memo 안내 포함, 기능은 미구현).
USER_INSTRECTION_REGACY = """You are playing a text-based room escape game.
Your goal is to solve puzzles and escape.
You receive the current scene, available targets, tools in your bag,
and a history of actions and environment feedback.

Available commands:
click(ITEM_NUMBER): Examine or interact with a listed scene item, or collect a visible tool.
move(SCENE_NUMBER): Move to a listed nearby scene.
apply(BAG_TOOL_NUMBER, SCENE_ITEM_NUMBER): Use a tool in your bag on a scene item.
input(TEXT, SCENE_ITEM_NUMBER): Submit a string to a scene item that accepts input.
craft(BAG_TOOL_NUMBER, BAG_TOOL_NUMBER): Combine two tools in your bag.
memo(): Read automatically recorded observations from earlier turns.

Use the numbers in the CURRENT observation. Numbers can change after each action.
Scene numbers and bag numbers are separate. Only use listed targets.
Learn from environment feedback and avoid repeating actions that do nothing.
Your final answer must be exactly one line:
Action: COMMAND
Replace COMMAND with one of the commands above using actual arguments.
Do not put explanations, Markdown, or multiple actions in the final answer.
"""


# job362의 원래 지시문. memo 비교의 한 줄 안내는 전용 래퍼에서 추가한다.
# 이전 예시 조건은 job490/535의 NAS manifest/source에 보존돼 있다.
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
Your final answer must be exactly one line:
Action: COMMAND
Replace COMMAND with one of the commands above using actual arguments.
Do not put explanations, Markdown, or multiple actions in the final answer.
"""


def parse_action(output, truncated=False, thinking=False):
    """추론 본문의 명령은 무시하고 최종 행동 한 줄만 해석한다."""
    # thinking 모드에서는 템플릿이 이미 <think>를 열어 둔다.
    text = output.strip()
    result = dict(reasoning="", final_answer="", action=None, parse_error=None)
    if thinking:
        if text.startswith("<think>"):
            text = text[len("<think>"):].lstrip()
        if text.count("</think>") != 1 or "<think>" in text:
            result["parse_error"] = "invalid_thinking_boundary"
        else:
            reasoning, text = text.split("</think>", 1)
            result["reasoning"] = reasoning.strip()
    elif "<think>" in text or "</think>" in text:
        result["parse_error"] = "unexpected_thinking_boundary"
    if result["parse_error"] is None:
        result["final_answer"] = text.strip()
        candidate = re.sub(r"^Action:[ \t]*", "", text.strip(), flags=re.IGNORECASE)
        candidate = re.sub(r"^[A-Za-z]+(?=\()", lambda m: m.group(0).lower(), candidate)
        if "\n" in candidate or "\r" in candidate or not ACTION_PATTERN.fullmatch(candidate):
            result["parse_error"] = "invalid_final_action"
        else:
            result["action"] = candidate
    if truncated:
        result.update(action=None, parse_error="generation_truncated")
    return result


def prepare_inputs(tokenizer, observation, history, memory, context_limit,
                   max_new_tokens, thinking=False):
    """현재 관찰을 유지하고 오래된 이력을 먼저 제거한다."""
    retained = list(history[-memory:]) if memory else []
    dropped = len(history) - len(retained)
    while True:
        content = (USER_INSTRUCTION + "\nRecent action history:\n"
                   + json.dumps(retained, ensure_ascii=False, indent=2)
                   + "\n\nCurrent observation:\n" + observation)
        messages = [{"role": "user", "content": content}]
        prompt = tokenizer.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True, enable_thinking=thinking)
        expected_suffix = "<think>\n" if thinking else "<think>\n\n</think>\n\n"
        if not prompt.endswith(expected_suffix):
            raise ValueError("Unexpected Qwen3.5 chat template suffix")
        inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
        if inputs["input_ids"].shape[1] + max_new_tokens <= context_limit:
            return messages, prompt, inputs, dropped
        if not retained:
            raise ValueError("Current observation and instructions exceed context_limit")
        retained.pop(0)
        dropped += 1


def react_to_output(game, output, truncated=False, thinking=False):
    parsed = parse_action(output, truncated, thinking)
    action = parsed["action"]
    valid = action is not None
    before = game.current_scene
    keys_before = global_vars.count.key_steps
    tools_before = global_vars.count.tool_collected
    targets, errors = [], []
    if valid:
        bag = {i: ("tool", name) for i, name in enumerate(global_vars.bag.tools, start=1)}
        targets, errors = audit_action_targets(action, dict(game.action_cache), bag)
        feedback = game.react(action)
    else:
        boundary = "Finish the thinking section with </think>, then " if thinking else ""
        feedback = ("No action was executed. " + boundary
                    + "Output exactly one line: Action: COMMAND. "
                      "Finish within the output limit.")
    key_delta = global_vars.count.key_steps - keys_before
    tool_delta = global_vars.count.tool_collected - tools_before
    reported_end = valid and "game end" in feedback.lower()
    error_type, outcome, engine_error = classify_action(
        valid, errors, feedback, reported_end, key_delta, tool_delta, game.current_scene != before)
    return dict(**parsed, format_valid=valid, action_targets=targets, target_errors=errors,
                error_type=error_type, action_outcome=outcome, engine_error=engine_error,
                feedback=feedback, scene_before=before, scene_after=game.current_scene,
                key_steps=global_vars.count.key_steps, tools_collected=global_vars.count.tool_collected,
                key_steps_delta=key_delta, tools_collected_delta=tool_delta,
                game_end_detected=reported_end, actual_escape=actual_escape(game))


def load_text_model(model_path):
    """텍스트 가중치만 로드하고 누락·불일치 시 실험을 중단한다."""
    config = Qwen3_5Config.from_pretrained(model_path, local_files_only=True).text_config
    # Transformers의 qwen3_5_text PrefixChange가 language_model 접두사를 변환한다.
    model, info = Qwen3_5ForCausalLM.from_pretrained(
        model_path, config=config, dtype=torch.bfloat16, attn_implementation="sdpa",
        local_files_only=True, output_loading_info=True)
    audit = {key: [str(value) for value in info.get(key, [])]
             for key in ("missing_keys", "unexpected_keys", "mismatched_keys", "error_msgs")}
    if any(audit.values()):
        raise RuntimeError("Text checkpoint loading failed: " + json.dumps(audit))
    return model.to("cuda").eval(), audit


def make_generation_config(tokenizer, model, options):
    """기본 EOS와 Qwen의 대화 턴 종료 토큰을 모두 종료 조건에 넣는다."""
    eos = model.generation_config.eos_token_id
    stop_ids = set(eos if isinstance(eos, (list, tuple)) else [eos])
    stop_ids.discard(None)
    if tokenizer.eos_token_id is not None:
        stop_ids.add(tokenizer.eos_token_id)
    # 이 revision의 text_config EOS는 endoftext이고, 실제 응답 끝은 im_end다.
    chat_end = tokenizer.get_vocab().get("<|im_end|>")
    if chat_end is None:
        raise ValueError("Qwen3.5 tokenizer is missing the chat end token")
    stop_ids.add(chat_end)
    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else chat_end
    return GenerationConfig(**options, eos_token_id=sorted(stop_ids), pad_token_id=pad_id)


def decode_response(tokenizer, token_ids, generation):
    """마지막 종료 토큰 하나만 제거하고 추론·내용 토큰은 보존한다."""
    stop_ids = set(generation.eos_token_id)
    stopped = bool(token_ids) and token_ids[-1] in stop_ids
    truncated = len(token_ids) >= generation.max_new_tokens and not stopped
    answer_ids = token_ids[:-1] if stopped else token_ids
    return dict(raw_output=tokenizer.decode(token_ids, skip_special_tokens=False),
                output_without_eos=tokenizer.decode(answer_ids, skip_special_tokens=False),
                stopped_on_eos=stopped, stop_token_id=token_ids[-1] if stopped else None,
                generation_truncated=truncated)


def package_versions():
    result = {}
    for name in ("torch", "transformers", "peft", "accelerate", "huggingface-hub",
                 "flash-linear-attention", "causal-conv1d", "kernels"):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    # 독립적인 실제 탈출 판정은 현재 이 게임에 대해서만 구현돼 있다.
    parser.add_argument("--game", choices=["game1-1-easy"], default="game1-1-easy")
    parser.add_argument("--max_turns", type=int, default=200)
    parser.add_argument("--thinking", action="store_true")
    parser.add_argument("--max_new_tokens", type=int, default=None)
    parser.add_argument("--context_limit", type=int, default=8192)
    parser.add_argument("--memory", type=int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--temperature", type=float, default=0.7)
    parser.add_argument("--top_p", type=float, default=1.0)
    parser.add_argument("--log_dir", type=Path, default=LOG_DIR)
    parser.add_argument("--dry_run", action="store_true",
                        help="CPU에서 첫 입력을 확인한다. 가중치·GPU·로그 파일을 사용하지 않는다.")
    args = parser.parse_args(argv)
    if args.max_new_tokens is None:
        args.max_new_tokens = 2048 if args.thinking else 256
    if args.max_turns < 1 or args.memory < 0 or not 0 <= args.seed < 2**32:
        parser.error("Invalid turns, memory or seed")
    if not 0 < args.max_new_tokens < args.context_limit <= 16384:
        parser.error("Require 0 < max_new_tokens < context_limit <= 16384")
    if not 0 < args.temperature <= 2 or not 0 < args.top_p <= 1:
        parser.error("Invalid temperature or top_p")
    if not args.dry_run and not os.environ.get("SLURM_JOB_ID"):
        parser.error("GPU inference must run through Slurm; use --dry_run for CPU checks")
    return args


def main(argv=None):
    args = parse_args(argv)
    model_path = Path(snapshot_download(MODEL_ID, revision=REVISION, cache_dir=CACHE_DIR,
                                        local_files_only=True))
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    game_path = REPO_DIR / "data" / (args.game + ".yaml")
    global_vars.reset_global_vars()
    game = Graph(str(game_path), use_index=True)
    messages, prompt, inputs, _ = prepare_inputs(
        tokenizer, game.describe(), [], args.memory, args.context_limit,
        args.max_new_tokens, args.thinking)
    options = dict(max_new_tokens=args.max_new_tokens, do_sample=True,
                   temperature=args.temperature, top_p=args.top_p, top_k=0,
                   repetition_penalty=1.0, num_beams=1, use_cache=True)
    settings = dict(model=MODEL_ID, model_revision=REVISION, model_path=str(model_path),
                    game=args.game, max_turns=args.max_turns, seed=args.seed,
                    thinking=args.thinking, memory=args.memory, context_limit=args.context_limit,
                    generation_options=options, user_instruction=USER_INSTRUCTION,
                    training=False, model_class="Qwen3_5ForCausalLM", dtype="bfloat16",
                    attention="sdpa", packages=package_versions())
    if args.dry_run:
        print(json.dumps(dict(**settings, input_messages=messages,
                              input_tokens=inputs["input_ids"].shape[1], prompt_suffix=prompt[-60:]),
                         ensure_ascii=False, indent=2))
        return

    args.log_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(KST).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    run_dir = args.log_dir / run_id
    run_dir.mkdir()
    # 실행 코드와 설정 원본도 NAS에 남겨 이후 모델 변경과 구분한다.
    sources = [Path(__file__), PROJECT_DIR / "play_escape_deepseek.py",
               PROJECT_DIR / "escape_rewards.py", PROJECT_DIR / "run_escape_qwen35.sh",
               PROJECT_DIR / "qwen35_env/pyproject.toml", PROJECT_DIR / "qwen35_env/uv.lock",
               game_path]
    sources.extend(sorted((REPO_DIR / "src/env").glob("*.py")))
    source_hashes = {}
    for source in sources:
        relative = source.relative_to(PROJECT_DIR)
        destination = run_dir / "sources" / relative
        destination.parent.mkdir(parents=True, exist_ok=True)
        data = source.read_bytes()
        destination.write_bytes(data)
        source_hashes[str(relative)] = hashlib.sha256(data).hexdigest()
    log_path = run_dir / "events.jsonl"
    started = time.monotonic()
    turns = 0
    outcomes = Counter()
    history = []
    reason = "error"
    reported_end = False
    cuda_ready = False
    def terminate(signum, frame):
        raise SystemExit(128 + signum)
    previous_handler = signal.signal(signal.SIGTERM, terminate)
    with log_path.open("x", encoding="utf-8") as stream:
        def write_log(event, **fields):
            stream.write(json.dumps(dict(event=event, timestamp_kst=now(), run_id=run_id, **fields),
                                    ensure_ascii=False, allow_nan=False) + "\n")
            stream.flush()
        write_log("start", **settings, node=socket.gethostname(),
                  slurm_job_id=os.environ.get("SLURM_JOB_ID"), source_sha256=source_hashes,
                  game_sha256=hashlib.sha256(game_path.read_bytes()).hexdigest(),
                  chat_template_sha256=hashlib.sha256((model_path / "chat_template.jinja").read_bytes()).hexdigest())
        print(f"Model: {MODEL_ID}\nThinking: {args.thinking}\nLog: {log_path}", flush=True)
        try:
            if not torch.cuda.is_available():
                raise RuntimeError("No CUDA GPU in Slurm allocation")
            random.seed(args.seed)
            torch.manual_seed(args.seed)
            torch.set_num_threads(int(os.environ.get("SLURM_CPUS_PER_TASK", "2")))
            torch.cuda.reset_peak_memory_stats()
            cuda_ready = True
            model, loading_info = load_text_model(model_path)
            generation = make_generation_config(tokenizer, model, options)
            write_log("model_loaded", loading_info=loading_info, gpu=torch.cuda.get_device_name(0),
                      parameters=sum(p.numel() for p in model.parameters()),
                      generation_config=generation.to_dict())
            reason = "max_turns"
            for turn in range(args.max_turns):
                observation = game.describe()
                messages, prompt, inputs, dropped = prepare_inputs(
                    tokenizer, observation, history, args.memory, args.context_limit,
                    args.max_new_tokens, args.thinking)
                input_ids = inputs["input_ids"][0].tolist()
                tick = time.monotonic()
                with torch.inference_mode():
                    outputs = model.generate(**inputs.to("cuda"), generation_config=generation)
                token_ids = outputs[0, len(input_ids):].tolist()
                elapsed = time.monotonic() - tick
                decoded = decode_response(tokenizer, token_ids, generation)
                result = react_to_output(game, decoded["output_without_eos"],
                                         decoded["generation_truncated"], args.thinking)
                reported_end |= result["game_end_detected"]
                turns += 1
                outcomes[result["action_outcome"]] += 1
                write_log("step", turn=turn, observation=observation, input_messages=messages,
                          input_token_ids=input_ids, input_tokens=len(input_ids),
                          response_token_ids=token_ids, generated_tokens=len(token_ids),
                          prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
                          dropped_history_turns=dropped, generation_seconds=round(elapsed, 3),
                          **decoded, **result)
                print(f"Turn {turn} | {result['scene_before']} | {result['action']} | "
                      f"{result['action_outcome']} | tokens={len(token_ids)} | {elapsed:.2f}s", flush=True)
                print("Environment:", result["feedback"], flush=True)
                history.append(dict(position=result["scene_before"], action=result["action"],
                                    parse_error=result["parse_error"], feedback=result["feedback"]))
                # 감사용 내부 상태와 추론 원문은 다음 프롬프트에 전달하지 않는다.
                if result["actual_escape"]:
                    reason = "actual_escape"
                    break
                if result["engine_error"] and not result["target_errors"]:
                    raise RuntimeError(result["feedback"])
        except KeyboardInterrupt:
            reason = "keyboard_interrupt"
            raise
        except SystemExit:
            reason = "terminated"
            raise
        except Exception as exc:
            reason = "error"
            write_log("error", error_type=type(exc).__name__, message=str(exc))
            raise
        finally:
            summary = dict(reason=reason, turns=turns, action_outcome_counts=dict(outcomes),
                           key_steps=global_vars.count.key_steps,
                           tools_collected=global_vars.count.tool_collected,
                           game_end_detected=reported_end, actual_escape=actual_escape(game),
                           elapsed_seconds=round(time.monotonic() - started, 3),
                           max_memory_allocated_gib=(torch.cuda.max_memory_allocated() / 2**30
                                                     if cuda_ready else None),
                           max_memory_reserved_gib=(torch.cuda.max_memory_reserved() / 2**30
                                                    if cuda_ready else None))
            write_log("end", **summary)
            (run_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2))
            signal.signal(signal.SIGTERM, previous_handler)
            print(f"Finished: {reason}\nLog: {log_path}", flush=True)


if __name__ == "__main__":
    main()
