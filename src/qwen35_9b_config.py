"""9B 비교의 고정 모델 출처. 기존 4B 실행기의 상수는 변경하지 않는다."""

from pathlib import Path

MODEL_ID = 'Qwen/Qwen3.5-9B'
REVISION = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
CACHE_DIR = Path('/home/jaehyun/.cache/huggingface/hub')
LOG_ROOT = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b')
