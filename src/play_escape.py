from datetime import datetime, timezone, timedelta
from pathlib import Path
import json
import sys
import uuid

project_dir = Path(__file__).resolve().parent
repo_dir = project_dir / "EscapeBench"
sys.path.insert(0, str(repo_dir / "src"))

from env import global_vars
from env.graph import Graph


KST = timezone(timedelta(hours=9))


def now():
    return datetime.now(KST).isoformat()


game_name = "game1-1-easy"
game_path = repo_dir / "data" / f"{game_name}.yaml"

log_dir = Path("/mnt/nas/jaehyun/RL_Project/logs/human")
log_dir.mkdir(parents=True, exist_ok=True)

run_id = (
    datetime.now(KST).strftime("%Y%m%d_%H%M%S")
    + "_"
    + uuid.uuid4().hex[:8]
)
log_path = log_dir / f"{run_id}.jsonl"

global_vars.reset_global_vars()
game = Graph(str(game_path), use_index=True)

turn = 0
end_reason = "unknown"

with log_path.open("x", encoding="utf-8") as log_file:

    def write_log(event, **fields):
        record = {
            "timestamp_kst": now(),
            "run_id": run_id,
            "event": event,
            **fields,
        }
        log_file.write(json.dumps(record, ensure_ascii=False) + "\n")
        log_file.flush()

    write_log(
        "start",
        game=game_name,
        game_path=str(game_path),
        player="human",
        use_index=True,
    )

    print(f"EscapeBench: {game_name}")
    print(f"Log file: {log_path}")
    print("Actions: click(N), move(N), apply(TOOL_N, ITEM_N)")
    print("         input(TEXT, ITEM_N), craft(TOOL_N, TOOL_N)")
    print("Type exit to quit.")

    try:
        while True:
            observation = game.describe()
            scene_before = game.current_scene

            print(f"\n--- Turn {turn} ---")
            print(observation)

            action = input("\nYour action: ").strip()

            if action.lower() == "exit":
                end_reason = "user_exit"
                break
            if not action:
                continue

            feedback = game.react(action)

            # 원본 실행 방식과 같은 종료 판정.
            # 향후 실험에서는 실제 출구 상태 기반 판정으로 교체.
            game_end_detected = "game end" in feedback.lower()

            write_log(
                "step",
                turn=turn,
                scene_before=scene_before,
                observation=observation,
                action=action,
                feedback=feedback,
                scene_after=game.current_scene,
                key_steps=global_vars.count.key_steps,
                tools_collected=global_vars.count.tool_collected,
                game_end_detected=game_end_detected,
            )

            print("\n" + feedback)
            turn += 1

            if game_end_detected:
                end_reason = "game_end_detected"
                print("\nEscape completed.")
                break

    except EOFError:
        end_reason = "input_closed"
        print("\nInput closed.")

    except KeyboardInterrupt:
        end_reason = "keyboard_interrupt"
        print("\nStopped.")

    except Exception as exc:
        end_reason = "error"
        write_log(
            "error",
            turn=turn,
            error_type=type(exc).__name__,
            message=str(exc),
        )
        raise

    finally:
        write_log("end", turns=turn, reason=end_reason)
        print(f"\nLog saved: {log_path}")