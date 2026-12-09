#!/bin/bash
#SBATCH --job-name=escape_deepseek
#SBATCH --partition=a5000
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=16G
#SBATCH --time=02:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/deepseek_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/deepseek_%j.err

set -euo pipefail

# 기본 실행은 최대 200턴이다. 뒤에 전달한 인자로 턴 수와 출력 예산을 바꿀 수 있다.
exec /home/jaehyun/RL_Project/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/play_escape_deepseek.py "$@"
