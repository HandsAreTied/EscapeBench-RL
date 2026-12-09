#!/bin/bash
#SBATCH --job-name=escape_eval
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=2-00:00:00
#SBATCH --output=escape_eval_%j.out
#SBATCH --error=escape_eval_%j.err
set -euo pipefail
if [[ -n "${SLURM_SUBMIT_DIR:-}" ]]; then
  project_root=$SLURM_SUBMIT_DIR
else
  project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
fi
cd "$project_root"
export TOKENIZERS_PARALLELISM=false
exec "${PYTHON:-python3}" -u src/evaluate_escape.py "$@"
