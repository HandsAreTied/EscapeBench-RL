#!/bin/bash
#SBATCH --job-name=ppo_reward_dev
#SBATCH --partition=dev
#SBATCH --qos=dev
#SBATCH --gres=gpu:1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=48G
#SBATCH --time=02:00:00
#SBATCH --chdir=/home/jaehyun/RL_Project
#SBATCH --output=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_reward_dev_%j.out
#SBATCH --error=/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_reward_dev_%j.err

set -euo pipefail
export TOKENIZERS_PARALLELISM=false
export HF_HUB_OFFLINE=1
export HF_HOME=/home/jaehyun/.cache/huggingface
export PYTHONNOUSERSITE=1
unset PYTHONPATH

condition=${1:?base 또는 loop}
part=${2:?1 또는 2}
bundle=${3:?이번 비교의 NAS 디렉터리}
case "$condition" in
    base) penalty=0 ;;
    loop) penalty=-0.02 ;;
    *) exit 2 ;;
esac
case "$part" in 1|2) ;; *) exit 2 ;; esac
if [[ "$part" == 1 ]]; then
    origin=(--init_policy /mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_hints/20261123_035159_75372999/checkpoint_064)
else
    IFS= read -r previous_checkpoint < "$bundle/${condition}_checkpoint.txt"
    [[ -f "$previous_checkpoint/training_state.pt" ]]
    origin=(--resume "$previous_checkpoint")
fi

log_dir="$bundle/${condition}_part${part}"
/home/jaehyun/RL_Project/qwen35_env/.venv/bin/python -u \
    /home/jaehyun/RL_Project/src/train_escape_ppo_qwen35.py \
    "${origin[@]}" --updates 32 --rollout_turns 32 --episode_turns 512 --segment_reset_end \
    --hint_stuck_turns 50 --hint_window_turns 10 --eval_hints --eval_turns 512 \
    --loop_tracking --loop_penalty "$penalty" --loop_window 12 --loop_visit_threshold 3 \
    --log_dir "$log_dir"

# 이 비교/조건/구간만의 단일 결과를 사용한다. 다른 실행의 최신 폴더를 검색하지 않는다.
shopt -s nullglob
summaries=("$log_dir"/*/summary.json)
[[ ${#summaries[@]} == 1 ]]
summary=${summaries[0]}
expected_turns=$((part * 1024))
expected_updates=$((part * 32))
jq -e --argjson turns "$expected_turns" --argjson updates "$expected_updates" \
    '.reason == "completed" and .completed_train_turns == $turns and .completed_updates == $updates' \
    "$summary" > /dev/null
printf -v checkpoint_name 'checkpoint_%03d' "$expected_updates"
checkpoint="${summary%/summary.json}/$checkpoint_name"
[[ -f "$checkpoint/training_state.pt" ]]
printf '%s\n' "$checkpoint" > "$bundle/${condition}_checkpoint.txt.tmp"
mv "$bundle/${condition}_checkpoint.txt.tmp" "$bundle/${condition}_checkpoint.txt"
