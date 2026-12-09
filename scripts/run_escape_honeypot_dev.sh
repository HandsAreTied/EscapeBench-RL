#!/bin/bash
#SBATCH --job-name=honeypot_dev
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --signal=USR1@600
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/honeypot_dev_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/honeypot_dev_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
export PYTHONNOUSERSITE=1
unset PYTHONPATH
# srun의 작업 step에 Slurm 조기 종료 신호를 전달한다.
srun /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/run_escape_honeypot.py "$@"
