# 기존 학습 및 서버 평가 실행 안내

이 문서는 과거 실험의 학습과 재개 경로를 보존한다. 배포된 Actor만 평가할 때는 [공통 실행기](REPRODUCING.md#학습-모델-평가)를 사용한다.

## 기존 서버 실행

### 실행 환경

실험은 Linux와 Slurm 환경에서 수행했다. GPU 실행기는 Slurm 할당을 확인한다. Python 3.11과 CUDA 지원 NVIDIA GPU가 필요하며, 실제 패키지 버전은 `qwen35_env/pyproject.toml` 및 `qwen35_env/uv.lock`에 고정되어 있다. 루트 `pyproject.toml`은 과거 모델용이다.

아래 명령은 실험에 사용한 기존 진입점과 옵션이다. **이 문서의 기존 학습 및 평가 실행기는 실험 서버의 절대경로와 검증 기록에 의존하므로, 다른 서버에서 환경 설치만으로 즉시 실행되지는 않는다.** 학습 재개용 체크포인트와 Expert 데이터의 외부 다운로드 링크는 제공하지 않는다. Actor 평가에는 README의 공통 실행기를 사용한다.

### 1. 설치

저장소 루트에서 실행한다. `uv`가 설치되어 있어야 한다.

```bash
git submodule update --init --recursive
cd qwen35_env
uv sync --frozen
cd ..
```

### 2. 경로와 실행 자원

| 설정 위치 | 확인할 내용 |
|---|---|
| `src/qwen35_9b_config.py` | 기본 모델 revision, 모델 캐시 `CACHE_DIR`, 결과 `LOG_ROOT` |
| `src/play_escape_qwen35_9b_goal.py` | 다운로드 검증 기록 `VERIFICATION` |
| `src/train_escape_ppo_qwen35_9b_multienv.py` | 기준 평가 기록 `BASELINE` |
| `src/train_escape_expert_sft.py` | Expert, 교정 데이터 기본 경로 또는 `--data` |
| `src/train_escape_sft_ppo.py` | 초기 SFT 체크포인트와 기존 비교 실행 경로 |
| `src/escape_gail.py` | Expert A/B 자료 경로 또는 GAIL의 `--expert_root` |
| `scripts/*.sh` | 작업 경로, Python 경로, 로그 경로, 파티션, QoS, 시간제한 |

일부 실행기는 과거 manifest 및 소스 해시를 확인한다. 경로와 소스를 변경한 배포본에서 기존 체크포인트의 검사를 임의로 우회하면 동일 실행을 재현했다고 볼 수 없다. 경로 설정 분리와 외부 체크포인트 로딩은 별도의 호환성 검증 대상이다.

### 3. 기본 모델 다운로드 및 검증

`CACHE_DIR`와 `LOG_ROOT`를 확인한 뒤 네트워크가 가능한 환경에서 실행한다.

```bash
qwen35_env/.venv/bin/python src/download_qwen35_9b.py
```

다운로드 스크립트는 고정 revision의 파일 크기, 해시, 가중치 인덱스, 토크나이저를 검증하고 `verification.json`을 기록한다. 실행기의 `VERIFICATION`은 해당 기록을 가리켜야 한다. Slurm 스크립트는 이후 오프라인 로딩을 사용하므로 모델 다운로드를 먼저 완료해야 한다.

### 4. CPU 사전검사

모델 snapshot, 다운로드 검증 기록 및 각 실행기가 요구하는 파일이 있어야 한다. `--check`는 GPU 추론을 수행하지 않는다.

```bash
# Baseline 입력 구성 검사
qwen35_env/.venv/bin/python src/play_escape_qwen35_9b_batch_scenarios.py --check

# GAIL 학습 입력/출처 검사: SFT 체크포인트와 Expert A/B 자료 필요
qwen35_env/.venv/bin/python src/train_escape_gail.py train \
  --check --smoke --train_seeds 2701
```

전체 테스트는 `tests/`에 있다. 일부 테스트도 실험 데이터와 모델 캐시를 참조하므로 파일 준비 없이 모든 테스트가 실행되는 것은 아니다.

### 5. 학습에 사용한 진입점

Slurm 스크립트의 경로, 파티션 설정을 완료한 환경에서 실행한다.

```bash
# 원본 모델에서 PPO
sbatch scripts/run_escape_ppo_potential_multienv.sh

# Expert 시범 및 교정 자료로 SFT
sbatch scripts/run_escape_expert_sft.sh --data /PATH/TO/sft.jsonl

# SFT 초기 정책에서 GAIL-PPO
sbatch scripts/run_escape_gail.sh
```

GAIL의 기본 설정은 Train 2환경 × 4seed에서 각각32행동, 총256행동마다 PPO 업데이트를 수행한다. 총64주기이며, 기본값의 SFT 체크포인트와 Expert 자료 경로를 먼저 확인한다. 재개 명령은 다음과 같다.

```bash
sbatch scripts/run_escape_gail.sh resume --checkpoint /PATH/TO/CHECKPOINT
```

### 6. 동일 조건 동결 평가

3환경 × seed1601~1604 × 최대2048행동을 사용한다. 아래 경로 자리표시자는 해당 정책의 체크포인트로 바꾼다. 평가 중 정책 업데이트는 없다.

```bash
# Baseline: 스크립트의 8시간 기본 제한을 덮어쓴다.
sbatch --time=2-00:00:00 scripts/run_escape_qwen35_9b_batch_scenarios.sh \
  --games game1-1-easy game2-1-easy game3-2-easy \
  --seeds 1601 1602 1603 1604 --turns 2048 \
  --soft_minutes 2865 --hard_minutes 2875

# PPO
sbatch --time=2-00:00:00 scripts/run_escape_ppo_potential_eval.sh \
  --checkpoint /PATH/TO/PPO_CHECKPOINT \
  --games game1-1-easy game2-1-easy game3-2-easy \
  --seeds 1601 1602 1603 1604 --turns 2048 \
  --soft_minutes 2865 --hard_minutes 2875

# SFT
sbatch --time=2-00:00:00 scripts/run_escape_expert_sft_eval.sh \
  --checkpoint /PATH/TO/SFT_CHECKPOINT \
  --games game1-1-easy game2-1-easy game3-2-easy \
  --seeds 1601 1602 1603 1604 --turns 2048 \
  --soft_minutes 2865 --hard_minutes 2875

# SFT+GAIL-PPO: 위와 같은 3환경, 4seed, 2048행동이 기본값
sbatch scripts/run_escape_gail_eval.sh --checkpoint /PATH/TO/GAIL_CHECKPOINT
```

48시간은 예상 소요시간이 아닌 작업 제한이다. 실제 소요시간은 하드웨어, 탈출 시점, Reasoning 생성 길이에 따라 달라진다.

### 7. 결과 확인

각 run의 `manifest.json`에는 설정과 출처, `events.jsonl`에는 행동 이력, `summary.json`에는 종료 이유와 실제 탈출 결과를 기록한다. 작업 종료가 모든 평가의 완료를 뜻하지는 않으므로 `summary.json`의 종료 이유와 각 시행 상태를 확인한다.

저장소의 집계는 [`results/evaluation_summary.json`](../results/evaluation_summary.json)을 참고한다. 학습 중 탈출을 최종 모델의 평가 성공 수에 섞지 않는다.


