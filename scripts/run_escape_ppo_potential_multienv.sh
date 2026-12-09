#!/bin/bash
#SBATCH --job-name=ppo_potential_multi
#SBATCH --partition=a6000
#SBATCH --qos=normal
#SBATCH --nodelist=hailolab-a6000
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_potential_multi_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_potential_multi_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
# Slurm owns GPU selection; never override CUDA_VISIBLE_DEVICES with a physical index.
exec qwen35_env/.venv/bin/python -u src/train_escape_ppo_qwen35_9b_potential.py \
  --train_seeds 2701 2702 2703 2704 \
  --compute_dtype float32 --max_batch_size 8 --diagnostic \
  --episode_turns 2048 --rounds 32 --updates 64 \
  --gamma .9998 --potential_scale 5 --step_cost .001 --repeat_cost .001 \
  --ppo_epochs 1 --minibatch_turns 4 \
  --soft_minutes 2865 --hard_minutes 2875 \
  --log_dir /mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/ppo_potential_multienv "$@"
