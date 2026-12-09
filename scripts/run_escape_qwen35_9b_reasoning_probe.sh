#!/bin/bash
#SBATCH --job-name=probe_9b_reasoning
#SBATCH --partition=a6000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/probe_9b_reasoning_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/probe_9b_reasoning_%j.err

set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
export PYTHONNOUSERSITE=1
unset PYTHONPATH
exec /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/play_escape_qwen35_9b_reasoning_probe.py "$@"
