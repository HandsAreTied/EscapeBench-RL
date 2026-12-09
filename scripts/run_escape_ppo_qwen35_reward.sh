#!/bin/bash
#SBATCH --job-name=ppo_qwen35_reward
#SBATCH --partition=a5000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=04:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_qwen35_reward_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_qwen35_reward_%j.err

set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
export PYTHONNOUSERSITE=1
unset PYTHONPATH

# 두 비교 조건 모두 같은 정책에서 시작하며 가치 함수·optimizer는 초기화한다.
# 대조군은 --loop_penalty 0, 변경군은 --loop_penalty -0.02를 사용한다.
exec /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/train_escape_ppo_qwen35.py \
    --init_policy /mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_hints/20261123_035159_75372999/checkpoint_064 \
    --updates 64 --rollout_turns 32 --episode_turns 512 \
    --hint_stuck_turns 50 --hint_window_turns 10 --eval_hints --eval_turns 512 \
    --loop_tracking --loop_penalty -0.02 --loop_window 12 --loop_visit_threshold 3 \
    --log_dir /mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_reward "$@"
