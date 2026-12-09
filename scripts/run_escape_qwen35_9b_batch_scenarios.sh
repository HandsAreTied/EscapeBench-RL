#!/bin/bash
#SBATCH --job-name=batch_baseline
#SBATCH --partition=a6000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=08:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/batch_scenarios_baseline_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/batch_scenarios_baseline_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
exec /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
  /home/jaehyun/RL_Project/src/play_escape_qwen35_9b_batch_scenarios.py "$@"
