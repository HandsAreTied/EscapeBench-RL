#!/bin/bash
# 사용자가 첫 진단을 제출한 뒤 실행하는 일회성 지연 제출기.
cd /home/jaehyun/RL_Project || exit 1
  set -e
  sleep 3600
  while true; do
    jobs=$(squeue -h -u "$USER" -p dev)
    [ -z "$jobs" ] && break
    sleep 30
  done
  run_dir=/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/honeypot/dev_smoke_01
  /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -c 'import json,sys; from pathlib import Path; p=Path(sys.argv[1]); s=json.loads((p/"summary.json").read_text()); assert s["status"]=="paused" and s["diagnostic"] and (p/"checkpoints/latest.json").is_file()' "$run_dir"
  sbatch scripts/run_escape_honeypot_dev.sh --resume --run_dir "$run_dir"
