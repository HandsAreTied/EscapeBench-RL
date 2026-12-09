#!/bin/bash
#SBATCH --job-name=ppo_single1024
#SBATCH --partition=a5000
#SBATCH --qos=normal
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=12:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_single_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_single_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
exec qwen35_env/.venv/bin/python -u src/train_escape_ppo_qwen35_9b_potential.py \
  --single_trajectory --game game1-1-easy --train_seeds 2701 \
  --compute_dtype float32 --max_batch_size 1 --diagnostic \
  --episode_turns 1024 --rounds 256 --updates 4 \
  --soft_minutes 705 --hard_minutes 715 \
  --log_dir /mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/ppo_potential_single "$@"
