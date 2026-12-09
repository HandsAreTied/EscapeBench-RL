#!/bin/bash
#SBATCH --job-name=verify_ppo_multi
#SBATCH --partition=a6000
#SBATCH --qos=normal
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=01:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/verify_ppo_multi_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/verify_ppo_multi_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
validation_root=/mnt/nas/jaehyun/RL_Project/logs/validation/ppo_multienv_gpu_${SLURM_JOB_ID}
mkdir -p "$validation_root"
qwen35_env/.venv/bin/python -u src/train_escape_ppo_qwen35_9b_multienv.py \
  --smoke --soft_minutes 20 --hard_minutes 25 --log_dir "$validation_root/first"
checkpoint_path=$(qwen35_env/.venv/bin/python - "$validation_root/first" <<'PY'
import json,sys
from pathlib import Path
paths=list(Path(sys.argv[1]).glob('*/summary.json'))
assert len(paths)==1
d=json.loads(paths[0].read_text());assert d['reason']=='completed' and d['completed_updates']==1
print(d['latest_checkpoint'])
PY
)
qwen35_env/.venv/bin/python -u src/train_escape_ppo_qwen35_9b_multienv.py \
  --smoke --resume "$checkpoint_path" --soft_minutes 20 --hard_minutes 25 --log_dir "$validation_root/resumed"
qwen35_env/.venv/bin/python - "$validation_root" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);summaries=[]
for name,updates,turns in [('first',1,4),('resumed',2,8)]:
 p=next((root/name).glob('*/summary.json'));d=json.loads(p.read_text())
 assert d['reason']=='completed' and d['completed_updates']==updates and d['total_train_turns']==turns
 events=[json.loads(x) for x in (p.parent/'events.jsonl').read_text().splitlines()]
 update=[e for e in events if e['event']=='update'][-1]
 assert update['optimizer_steps']>0 and update['adapter_delta_l2']>0
 assert update['samples_by_game']=={'game1-1-easy':2,'game2-1-easy':2}
 ready=next(e for e in events if e['event']=='model_ready')
 if name=='resumed':assert ready['restored'] and ready['optimizer_state_count']>0
 summaries.append(d)
(root/'verification.json').write_text(json.dumps(dict(passed=True,process_resume_verified=True,summaries=summaries),indent=2))
print('GPU verification passed:',root/'verification.json')
PY
