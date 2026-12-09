# 실행 안내

아래 명령의 `python`은 Python 3.11을 사용한다. `<환경이름>`을 원하는 이름으로 바꾸고, 생성과 활성화에 같은 이름을 사용한다. 가상환경을 활성화한 터미널에서 이어서 실행한다.

## 행동 기록 재생과 환경 체험

저장된 Trajectory를 실제 환경에서 재생하거나 원본 EscapeBench 환경을 직접 조작한다. 아래 실행기는 언어 모델 대신 사용자가 Action을 입력하는 환경 체험용이다. Agent의 Plan, memo, 자동 힌트는 GPU 평가 실행기에 포함되어 있다.

### 설치와 환경 체험

저장소 루트에서 실행한다. Linux 기준이며 Python 3.11과 PyYAML만 사용한다. Git으로 받은 저장소는 먼저 `git submodule update --init --recursive`를 실행한다. 환경 코드와 데이터가 포함된 압축본은 이 단계를 생략한다.

```bash
python -m venv <환경이름>
source <환경이름>/bin/activate
pip install PyYAML==6.0.1
python scripts/play_cpu.py --game game1-1-easy
```

현재 장면의 번호를 확인하고 `click(N)`, `move(N)`, `apply(TOOL, ITEM)`, `input(TEXT, ITEM)`, `craft(TOOL, TOOL)`을 입력한다. 종료하려면 `exit`를 입력한다. `--game`에는 `game1-1-easy`, `game2-1-easy`, `game3-2-easy`를 사용할 수 있다.

환경 로딩만 확인하려면 다음 명령을 사용한다.

```bash
python scripts/play_cpu.py --game game1-1-easy --check
```

### Trajectory 재생

Baseline, PPO, SFT, SFT+GAIL-PPO의 평가 기록을 제공한다. 각 방법의 세 환경과 시드 1601~1604를 모두 포함해 총 48개다. 위의 CPU 환경 설치 후 실행한다.

```bash
# 한 턴씩 재생: Enter로 다음 턴, q로 종료
python scripts/replay_cpu.py --method sft --game game2-1-easy --seed 1601

# SFT 이후 GAIL-PPO 추가 학습 결과
python scripts/replay_cpu.py --method gail --game game2-1-easy --seed 1604

# 자동 재생: 턴 사이에 0.1초 대기
python scripts/replay_cpu.py --method baseline --game game1-1-easy --seed 1603 --auto --delay 0.1

# 1,200~1,250턴 보기: 이전 행동은 먼저 실행해 상태를 복원
python scripts/replay_cpu.py --method sft --game game2-1-easy --seed 1601 --start-turn 1200 --end-turn 1250

# 기록 목록과 전체 재생 검증
python scripts/replay_cpu.py --list
python scripts/replay_cpu.py --method ppo --game game1-1-easy --seed 1601 --check
```

턴 번호는 원본 로그처럼 0부터 시작한다. `--end-turn`도 재생 범위에 포함한다. `--check`는 화면 출력과 대기 없이 기록된 행동을 실행하고 원본 로그와 비교한다. `--end-turn`을 함께 지정하면 해당 구간까지만 검증한다.

재생기는 저장된 Action을 처음부터 순서대로 실행한다. 각 턴의 장면, 환경의 반응, 진행 단계, 수집 도구 수, 실제 탈출 여부를 원본과 대조하며 불일치가 발생하면 중단한다. Plan과 힌트는 당시 기록을 표시한다. `memo()`와 형식 오류는 환경을 바꾸지 않으므로 당시 응답을 표시하고 환경 상태가 유지되는지 확인한다. 새로운 모델 추론이나 Reward 계산은 수행하지 않는다.

[재생 파일 목록과 출처](../results/replays/manifest.json)에 원본 로그 및 재생 파일의 SHA256과 환경 파일의 SHA256을 기록했다. 원본의 토큰 배열과 전체 모델 출력은 제외하고 재생에 필요한 관찰, Action, Plan, 힌트, 결과를 압축해 저장했다. 별도 CPU 가상환경에서 48개 전체 기록의 89,109턴을 검증했으며 결과는 [verification.json](../results/replays/verification.json)에 있다.

### 저장된 결과 확인

별도 패키지나 모델 설치 없이 실행한다.

```bash
python -m json.tool results/evaluation_summary.json
python scripts/summarize_results.py
```

환경별 탈출 성공 횟수는 `counts_by_game`의 `escaped`와 `started`로 확인한다. [행동 분석](POLICY_TRAJECTORY_METRICS.md)에서는 탐색과 도구 사용 등의 차이를 확인할 수 있다.

## 학습 모델 평가

### 설치 및 모델 준비

[README](../README.md#학습-모델-평가)의 설치, 고정 revision 다운로드, 압축 해제 순서를 따른다. 평가용 라이브러리와 확인한 버전은 [requirements-eval.txt](../requirements-eval.txt)에 있다. 최소 호환 버전을 탐색한 결과가 아니라 서버에서 검증한 조합이다. 선택 도구 `uv`를 사용한다면 기존 `qwen35_env/uv.lock`으로 Python 패키지 환경을 구성할 수도 있다.

해당 프로젝트는 Slurm 환경에서 수행되었으며, 다른 환경에서는 정상적으로 동작하지 않을 수 있습니다.

새 평가 경로는 `SLURM_JOB_ID`를 요구하지 않으며 CUDA GPU가 있는 환경에서 직접 호출할 수 있다. Slurm 없는 환경에서의 실제 추론은 검증하지 않았고, CPU 모델 추론은 지원하지 않는다. `--check`는 기반 모델 파일과 Tokenizer를 준비한 상태에서 파일, 설정, Tokenizer, 환경과 Prompt 구성을 검사하며 실제 모델 로딩과 추론을 하지 않는다.

### 평가

```bash
python src/evaluate_escape.py \
  --bundle models/escape_models/ppo \
  --base_model_path models/qwen35-9b \
  --output_dir outputs/ppo --check

python src/evaluate_escape.py \
  --bundle models/escape_models/ppo \
  --base_model_path models/qwen35-9b \
  --output_dir outputs/ppo

python src/evaluate_escape.py --baseline \
  --base_model_path models/qwen35-9b --output_dir outputs/baseline
```

정책 폴더 이름은 `ppo`, `sft`, `sft_gail_ppo`다. GAIL에는 최종 `default` Actor 하나만 연결한다. `training.pt`, Critic, Discriminator, 고정 SFT reference, Expert 학습 데이터, 과거 평가 로그는 필요 없다. manifest의 서버 경로는 출처 기록으로만 남는다.

기본값은 세 환경, seed 1601~1604, 최대 2,048행동이다. `--games`, `--seeds`, `--turns`, `--soft_minutes`, `--hard_minutes`로 범위를 바꿀 수 있으며 명시한 변경은 결과 manifest의 `overrides`에 기록된다. Prompt나 생성 설정이 배포 manifest와 충돌하면 임의의 기본값을 넣지 않고 중단한다.

실행 중 기본 시간 상한은 soft 2,865분, hard 2,875분이다. 이는 완료 시간 예측이 아니다. 시간 제한에 걸린 시행은 `censored_time`으로 구분하며 이어하기용 체크포인트를 만들지 않는다.

### Slurm

저장소 루트에서 활성화한 평가 가상환경의 Python을 전달한다. 파티션과 QoS는 사용 환경에 맞게 선택한다.

```bash
export PYTHON="$(command -v python)"
sbatch scripts/run_escape_evaluation.sh \
  --bundle models/escape_models/ppo \
  --base_model_path models/qwen35-9b --output_dir outputs/ppo

# 1시간 제한 파티션에서 짧게 확인할 때
sbatch --time=01:00:00 scripts/run_escape_evaluation.sh \
  --bundle models/escape_models/sft_gail_ppo \
  --base_model_path models/qwen35-9b --output_dir outputs/smoke \
  --seeds 1601 --turns 2 --soft_minutes 10 --hard_minutes 12
```

기본 스크립트는 GPU 1장, CPU 4개, RAM 64GB, 최대 48시간을 요청한다. Slurm 시간 제한보다 실행기의 hard 제한이 짧도록 함께 조정한다. 짧은 진단 성공이 전체 12시행의 시간 내 완료를 보장하지 않는다.

### 결과와 검증

출력 폴더 아래 실행별 디렉터리를 만든다. `manifest.json`은 실제 경로, revision 확인 수준, 정책, 설정과 패키지 버전을 기록한다. `events.jsonl`과 `summary.json`은 기존 행동 로그 및 집계 형식을 유지한다. `--check`는 대신 `preflight.json`을 만들며 평가 결과로 집계하지 않는다.

로컬 폴더의 revision 출처를 확인할 수 없으면 `unverified`로 표시한다. Hugging Face snapshot 이름이 일치해도 가중치 전체의 해시를 대조한 것은 아니므로 `declared_not_content_verified`로 기록한다. Tokenizer와 모델 구조 일치만으로 원본 가중치의 동일성을 보증하지 않는다. 정확한 revision 다운로드는 위 준비 명령으로 수행한다.

[파일 목록과 검증 결과](PORTABLE_EVALUATION.md)를 참고한다. 기존 학습과 재개 코드는 변경하지 않았으며 해당 실행법은 [서버 학습 안내](TRAINING_SERVER.md)에 보존했다.

## 실험 프로토콜

| 항목 | 값 |
|---|---|
| 모델 revision | `c202236235762e1c871ad0ccb60c8ee5ba337b9a` |
| EscapeBench commit | `2d42347446a8e9ed4f058fa415d40afa194166a5` |
| 학습 환경 | `game1-1-easy`, `game2-1-easy` |
| 평가 환경 | `game1-1-easy`, `game2-1-easy`, `game3-2-easy` |
| 평가 seed | 1601, 1602, 1603, 1604 |
| 행동 예산 | 시행당 최대 2,048턴; 명령 시도와 memo 조회마다 1턴 |
| 출력 | 매 턴 Plan + Action |
| 기억 | 공개 관찰 메모, 최근 이력 10턴 |
| 힌트 | 50턴 연속 무진척 시 제공 |
| Reasoning | 새 힌트 턴에 ON, 그 외 OFF |
| 생성 | temperature 0.7, ON 출력 상한 4,192토큰 |

평가에서는 학습을 마친 정책의 가중치를 고정하고 각 환경을 처음부터 실행한다. 결과표의 분모는 환경당 4개의 평가 seed다. 학습 seed 간 변동은 별도 반복 학습이 필요한 분석 항목이다. Test 분리는 모델 학습에 사용하는 시나리오를 기준으로 하며, 3-2는 프로젝트의 이전 실행, 분석에도 사용되었다.

GAIL 판별자는 24개 공개 특징을 입력으로 받는 833-parameter MLP다. 보상은 `0.1*clip(expert_logit,-5,5)+10*actual_escape-0.001`이며, 고정 SFT 참조 정책에 대한 KL 비용을 추가한다. 학습 보상과 행동 결과의 관계는 공개 관찰, 원문 feedback, 환경 상태 변화를 대조하여 분석했다. 복구 성공에 대한 저평가는 일부 사례에서 확인되었고, 도구를 얻은 뒤 재방문하여 성공한 행동에 양수 보상이 부여된 사례도 확인했다.
