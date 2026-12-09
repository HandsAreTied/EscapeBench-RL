#!/bin/bash
# 정리된 경로에서 CPU 테스트만 찾는다. GPU smoke는 scripts/smoke에 별도 보관한다.
set -euo pipefail
project_root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)
cd "$project_root"
export PYTHONPATH="$project_root/src"
export PYTHONNOUSERSITE=1
export HF_HUB_OFFLINE=1
export CUDA_VISIBLE_DEVICES=""
exec "$project_root/qwen35_env/.venv/bin/python" -m unittest discover -s tests -p 'test_*.py' -v "$@"
