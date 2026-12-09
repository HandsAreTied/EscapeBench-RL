#!/bin/bash
#SBATCH --job-name=qwen35_escape_goal
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/qwen35_escape_goal_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/qwen35_escape_goal_%j.err

set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
export PYTHONNOUSERSITE=1
unset PYTHONPATH
exec /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/play_escape_qwen35_goal.py --max_turns 2048 --seed 202 "$@"
