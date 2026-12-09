#!/bin/bash
#SBATCH --job-name=potential_resume
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/potential_resume_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/potential_resume_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
exec qwen35_env/.venv/bin/python -u src/manage_escape_ppo_potential.py resume "$@"
