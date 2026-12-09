#!/bin/bash
#SBATCH --job-name=ppo_qwen35_hints
#SBATCH --partition=a5000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_qwen35_hints_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_qwen35_hints_%j.err

set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
export PYTHONNOUSERSITE=1
unset PYTHONPATH

# 기본은 원본 모델이며 --resume 경로를 주면 해당 학습 상태에서 이어간다.
# --updates는 추가 업데이트 수다. 전후 평가는 모두 힌트 없이 수행한다.
exec /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/train_escape_ppo_qwen35.py \
    --updates 64 --rollout_turns 32 --episode_turns 512 \
    --hint_stuck_turns 50 --hint_window_turns 10 --eval_turns 512 \
    --log_dir /mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_hints "$@"
