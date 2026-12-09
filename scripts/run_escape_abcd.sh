#!/bin/bash
#SBATCH --job-name=escape_abcd
#SBATCH --partition=a5000
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=00:15:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/abcd_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/abcd_%j.err

set -euo pipefail

# 배치와 각 시행의 로그 경로는 NAS를 사용한다.
exec /home/jaehyun/RL_Project/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/run_escape_abcd.py
