"""A–D 12회 비교를 순차 실행하고 원본 로그와 집계를 NAS에 보존한다."""

import argparse
from collections import Counter
import csv
from datetime import datetime, timedelta, timezone
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import uuid


PROJECT_DIR = Path(__file__).resolve().parent
PLAYER = PROJECT_DIR / "play_escape_llm.py"
OUTPUT_ROOT = Path("/mnt/nas/jaehyun/RL_Project/logs/llm/abcd")
KST = timezone(timedelta(hours=9))
OUTCOMES = [
    "progress", "move", "target_error", "no_effect",
    "format_error", "engine_error", "game_end", "unclassified",
]


def now():
    return datetime.now(KST).isoformat()


def write_manifest(path, manifest):
    """중간에 종료돼도 이전 상태 파일이 온전하도록 교체한다."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n",
        encoding="utf-8",
    )
    temporary.replace(path)


def summarize(run_dir, condition, seed, returncode):
    """완료된 로그의 지표와 프로세스 종료 상태를 함께 집계한다."""
    paths = list(run_dir.glob("*.jsonl"))
    records = []
    log_error = ""
    try:
        if len(paths) != 1:
            raise ValueError(f"Expected one JSONL file, found {len(paths)}")
        records = [json.loads(line) for line in paths[0].read_text().splitlines()]
    except (OSError, ValueError) as exc:
        log_error = str(exc)

    steps = [record for record in records if record.get("event") == "step"]
    end = records[-1] if records and records[-1].get("event") == "end" else {}
    counts = Counter(step["action_outcome"] for step in steps)
    completed = (
        returncode == 0
        and not log_error
        and end.get("reason") in {"max_turns", "game_end_detected"}
        and end.get("turns") == len(steps)
    )
    final_step = steps[-1] if steps else {}
    return {
        "condition": condition,
        "seed": seed,
        "status": "completed" if completed else "failed",
        "returncode": returncode,
        "turns": len(steps),
        "reason": end.get("reason", "missing_end"),
        **{outcome: counts[outcome] for outcome in OUTCOMES},
        "key_steps": final_step.get("key_steps"),
        "tools_collected": final_step.get("tools_collected"),
        "game_end_detected": end.get("game_end_detected"),
        "elapsed_seconds": end.get("elapsed_seconds"),
        "jsonl_path": str(paths[0]) if len(paths) == 1 else "",
        "console_path": str(run_dir / "console.log"),
        "log_error": log_error,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry_run", action="store_true",
                        help="GPU 실행과 파일 생성 없이 12회 계획을 출력한다.")
    args = parser.parse_args()

    runs = []
    for condition in ["A", "B", "C", "D"]:
        seeds = [42] if condition in {"A", "B"} else range(42, 47)
        for seed in seeds:
            runs.append({
                "condition": condition, "seed": seed, "status": "pending",
            })

    if args.dry_run:
        print(json.dumps({
            "game": "game1-1-easy", "max_turns": 30,
            "output_root": str(OUTPUT_ROOT), "runs": runs,
        }, ensure_ascii=False, indent=2))
        return 0
    if not os.environ.get("SLURM_JOB_ID"):
        parser.error("Slurm 할당 안에서 실행해야 합니다.")

    batch_id = datetime.now(KST).strftime("%Y%m%d_%H%M%S") + "_" + uuid.uuid4().hex[:8]
    batch_dir = OUTPUT_ROOT / batch_id
    batch_dir.mkdir(parents=True, exist_ok=False)
    source_hash = hashlib.sha256(PLAYER.read_bytes()).hexdigest()
    manifest = {
        "batch_id": batch_id,
        "started_at_kst": now(),
        "slurm_job_id": os.environ["SLURM_JOB_ID"],
        "status": "running",
        "player_sha256": source_hash,
        "batch_source_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "game": "game1-1-easy",
        "max_turns": 30,
        "runs": runs,
    }
    manifest_path = batch_dir / "manifest.json"
    write_manifest(manifest_path, manifest)
    print(f"Batch directory: {batch_dir}", flush=True)

    try:
        with (batch_dir / "summary.csv").open("x", encoding="utf-8", newline="") as summary_file:
            writer = None
            for index, run in enumerate(runs, start=1):
                if hashlib.sha256(PLAYER.read_bytes()).hexdigest() != source_hash:
                    raise RuntimeError("배치 실행 중 실행기 코드가 변경됐습니다.")
                condition, seed = run["condition"], run["seed"]
                run_dir = batch_dir / f"{condition}_seed_{seed}"
                run_dir.mkdir()
                command = [
                    sys.executable, "-u", str(PLAYER),
                    "--game", "game1-1-easy", "--max_turns", "30",
                    "--condition", condition, "--seed", str(seed),
                    "--log_dir", str(run_dir),
                ]
                run.update(status="running", command=command, started_at_kst=now())
                write_manifest(manifest_path, manifest)
                print(f"[{index}/12] {condition}, seed={seed}", flush=True)
                with (run_dir / "console.log").open("x", encoding="utf-8") as console:
                    process = subprocess.run(
                        command, cwd=PROJECT_DIR,
                        stdout=console, stderr=subprocess.STDOUT,
                        check=False,
                    )
                result = summarize(run_dir, condition, seed, process.returncode)
                if writer is None:
                    writer = csv.DictWriter(summary_file, fieldnames=list(result))
                    writer.writeheader()
                writer.writerow(result)
                summary_file.flush()
                run.update(
                    status=result["status"], returncode=process.returncode,
                    finished_at_kst=now(), jsonl_path=result["jsonl_path"],
                )
                write_manifest(manifest_path, manifest)
                print(f"  {result['status']}, turns={result['turns']}", flush=True)
                if result["status"] != "completed":
                    raise RuntimeError(f"실행 실패. 로그를 확인하세요: {run_dir}")
        manifest["status"] = "completed"
        return 0
    except BaseException as exc:
        manifest["status"] = "failed"
        manifest["error"] = f"{type(exc).__name__}: {exc}"
        for run in runs:
            if run["status"] == "running":
                run["status"] = "interrupted"
        raise
    finally:
        manifest["finished_at_kst"] = now()
        write_manifest(manifest_path, manifest)
        print(f"Batch status: {manifest['status']}", flush=True)
        print(f"Summary: {batch_dir / 'summary.csv'}", flush=True)


if __name__ == "__main__":
    sys.exit(main())
