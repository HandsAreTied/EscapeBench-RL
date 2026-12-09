#!/bin/bash
#SBATCH --job-name=escape_ppo
#SBATCH --partition=a6000
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=01:30:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_%j.err

set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
exec /home/jaehyun/RL_Project/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/train_escape_ppo.py "$@"
