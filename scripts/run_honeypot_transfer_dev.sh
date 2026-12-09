#!/bin/bash
#SBATCH --job-name=honeypot_transfer
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --signal=USR1@600
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/honeypot_transfer_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/honeypot_transfer_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
export PYTHONNOUSERSITE=1
unset PYTHONPATH
srun /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
  /home/jaehyun/RL_Project/scripts/run_honeypot_transfer.py "$@"
