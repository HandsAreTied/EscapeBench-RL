#!/bin/bash
#SBATCH --job-name=sft_ppo_eval
#SBATCH --partition=a6000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/sft_ppo_eval_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/sft_ppo_eval_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
exec qwen35_env/.venv/bin/python -u src/train_escape_sft_ppo.py eval "$@"
