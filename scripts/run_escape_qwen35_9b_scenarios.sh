#!/bin/bash
#SBATCH --job-name=base_9b_games
#SBATCH --partition=a6000
#SBATCH --qos=normal
#SBATCH --array=0-2%1
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=64G
#SBATCH --time=04:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/base_9b_games_%A_%a.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/base_9b_games_%A_%a.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
GAMES=(game1-1-easy game2-1-easy game3-2-easy)
TASK_INDEX=${SLURM_ARRAY_TASK_ID:?Submit this script as a Slurm array}
if [[ ! "$TASK_INDEX" =~ ^[012]$ ]]; then exit 2; fi
for arg in "$@"; do
  case "$arg" in --game|--game=*) echo 'The array selects the game; do not pass --game.' >&2; exit 2;; esac
done
exec /home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
  /home/jaehyun/RL_Project/src/play_escape_qwen35_9b_scenarios.py \
  --game "${GAMES[$TASK_INDEX]}" "$@"
