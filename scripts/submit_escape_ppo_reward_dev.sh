#!/bin/bash
# 사용자가 실행하면 독립 비교 두 조건을 각각 두 구간으로 나눠 순차 제출한다.
set -euo pipefail
cd /home/jaehyun/RL_Project
bundle_root=${PPO_DEV_BUNDLE_ROOT:-/mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_reward_dev}
mkdir -p "$bundle_root"
bundle=$(mktemp -d "$bundle_root/compare_$(date +%Y%m%d_%H%M%S)_XXXXXX")
printf 'condition\tpart\tjob_id\n' > "$bundle/jobs.tsv"
previous_job=''
submitted=()
cleanup_failed_submission() {
    if [[ ${#submitted[@]} -gt 0 ]]; then
        scancel "${submitted[@]}"
    fi
}
trap cleanup_failed_submission ERR
for condition in base loop; do
    for part in 1 2; do
        dependency=()
        if [[ -n "$previous_job" ]]; then
            dependency=(--dependency="afterok:$previous_job")
        fi
        job=$(sbatch --parsable --kill-on-invalid-dep=yes "${dependency[@]}" \
            --job-name="reward_${condition}_${part}" \
            scripts/run_escape_ppo_qwen35_reward_dev.sh "$condition" "$part" "$bundle")
        job=${job%%;*}
        [[ "$job" =~ ^[0-9]+$ ]]
        submitted+=("$job")
        printf '%s\t%s\t%s\n' "$condition" "$part" "$job" >> "$bundle/jobs.tsv"
        printf '%s part%s: job%s\n' "$condition" "$part" "$job"
        previous_job=$job
    done
done
trap - ERR
printf 'NAS 기록: %s\n' "$bundle"
