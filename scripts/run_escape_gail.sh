#!/bin/bash
#SBATCH --job-name=gail_ppo
#SBATCH --partition=a6000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/gail_ppo_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/gail_ppo_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
# GPU 번호는 Slurm 할당을 따른다. 첫 인자가 resume이면 같은 스크립트로 복원한다.
mode=train
if [[ ${1:-} == resume ]]; then
  mode=resume
  shift
fi
exec qwen35_env/.venv/bin/python -u src/train_escape_gail.py "$mode" \
  --soft_minutes 2865 --hard_minutes 2875 "$@"
