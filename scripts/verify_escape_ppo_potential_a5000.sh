#!/bin/bash
#SBATCH --job-name=verify_potential
#SBATCH --partition=a5000
#SBATCH --qos=normal
#SBATCH --gres=gpu:2
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=64G
#SBATCH --time=00:55:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/verify_potential_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/verify_potential_%j.err
set -euo pipefail
export TOKENIZERS_PARALLELISM=false HF_HUB_OFFLINE=1 PYTHONNOUSERSITE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
unset PYTHONPATH
validation_root=/mnt/nas/jaehyun/RL_Project/logs/validation/potential_a5000_${SLURM_JOB_ID}
mkdir -p "$validation_root"
nvidia-smi --query-gpu=index,name,memory.total --format=csv
qwen35_env/.venv/bin/python -u src/train_escape_ppo_qwen35_9b_potential.py \
  --diagnostic --compute_dtype float32 --max_batch_size 1 \
  --updates 1 --rounds 4 --train_seeds 2701 \
  --soft_minutes 40 --hard_minutes 45 --log_dir "$validation_root" "$@"
qwen35_env/.venv/bin/python - "$validation_root" <<'PY'
import json,sys
from pathlib import Path
root=Path(sys.argv[1]);paths=list(root.glob('*/summary.json'))
assert len(paths)==1
p=paths[0];report=json.loads(p.read_text())
assert report['reason']=='completed' and report['completed_updates']==1 and report['total_train_turns']==8
events=[json.loads(s) for s in (p.parent/'events.jsonl').read_text().splitlines()]
assert sum(e['event']=='gpu_smoke' and e['passed'] for e in events)==2
assert any(e['event']=='thinking_gradient_smoke' for e in events)
update=next(e for e in events if e['event']=='update')
assert update['optimizer_steps']==2 and update['adapter_delta_l2']>0
steps=[e for e in events if e['event']=='step']
assert len(steps)==8 and all(e['reward_components']['step_cost']==-.001 for e in steps)
for e in steps:
    assert abs(e['reward']-sum(e['reward_components'].values()))<1e-10
    assert e['reward_protocol']=='escape_potential_step_repeat_v1'
assert update['samples_by_game']=={'game1-1-easy':4,'game2-1-easy':4}
result=dict(passed=True,scope='FP32 dual-A5000 functional test; not task performance evidence',
            run=str(p.parent),summary=report,update=update,
            memory=next(e['devices'] for e in events if e['event']=='gpu_memory_final'))
(root/'verification.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
print('GPU verification passed:',root/'verification.json')
PY
