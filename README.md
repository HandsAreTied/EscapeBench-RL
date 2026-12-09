# The Great Escape

**언어 모델에게 방탈출 능력을 가르칠 수 있을까?**

**[학습 모델 다운로드 (escape_models.zip)](https://drive.google.com/file/d/1GCgFmdzUoExhkNK4PVwuGNj8cqY4y5To/view?usp=drive_link)**

## 빠른 실행과 결과 확인

결과 확인 코드

```bash
python --version
git clone --recurse-submodules https://github.com/HandsAreTied/EscapeBench-RL.git "<프로젝트폴더>"
cd "<프로젝트폴더>"

python -m venv "<환경이름>"
source "<환경이름>/bin/activate"
pip install PyYAML==6.0.1

python scripts/replay_cpu.py --method baseline --game game2-1-easy --seed 1601 --check
python scripts/replay_cpu.py --method ppo --game game2-1-easy --seed 1601 --check
python scripts/replay_cpu.py --method sft --game game2-1-easy --seed 1601 --check
python scripts/replay_cpu.py --method gail --game game2-1-easy --seed 1601 --check

python scripts/summarize_results.py
```

각각의 replay 명령에서 `FULL replay PASS`를 확인하고, 마지막 명령에서 출력하는 환경별 결과표를 비교하는 명령어이다. `PASS`는 저장된 기록과 재생 결과가 일치함을 뜻하며, 탈출 성공 여부는 `escaped`로 표시한다.

[PPT 보고서](reports/The_Great_Escape.pptx) | [PDF 보기](reports/The_Great_Escape.pdf) | [모델이 새 행동을 생성하는 평가 방법](#학습-모델-평가)

## 프로젝트 소개

The Great Escape는 EscapeBench에서 Qwen3.5-9B의 방탈출 능력을 Reinforcement Learning과 Imitation Learning으로 개선할 수 있는지 확인하는 프로젝트입니다. 방탈출 환경의 State, Action, Reward를 정의하고 원본 모델(Baseline)과 PPO, SFT, SFT + GAIL-PPO의 탈출 성과를 비교합니다.

Agent는 현재 장면과 가진 도구를 확인한 뒤 Plan과 Action을 출력.
행동 결과와 메모를 참고하면서 단서를 모으고 퍼즐을 해결.

### 실험 설정

- **환경:** [EscapeBench](https://github.com/qiancheng0/EscapeBench)
- **모델:** [Qwen3.5-9B](https://huggingface.co/Qwen/Qwen3.5-9B), LoRA 학습
- **학습 환경:** `1-1`, `2-1` / **평가 환경:** `1-1`, `2-1`, `3-2` (`3-2`는 학습 제외)
- **평가:** 방법과 환경별로 4개 Seed를 적용하고, 시행당 최대 2,048턴으로 제한. 프롬프트 구성과 힌트 설정은 학습과 평가에 동일하게 적용.

### 학습 방법

| 방법 | 학습 방식 |
|---|---|
| Baseline | 추가 학습 없이 원본 모델로 실행(Inference) |
| PPO | 탈출 여부, 진행 상황에 따른 Reward와 형식 오류, 반복적인 행동에 대한 감점으로 학습 |
| SFT | Expert demonstration과 교정 데이터로 Supervised Fine-Tuning |
| SFT + GAIL-PPO | Discriminator의 Reward를 사용해 SFT 모델을 PPO로 추가 학습 |

## 설치 환경과 의존성

모델을 평가하려면 모델 평가용 환경을, 저장된 기록을 재생하거나 직접 플레이하려면 기록 재생용 환경을 설치한다.

Linux 터미널 기준입니다. Python 버전은 3.11입니다.
아래 명령어로, Python 버전을 확인해주세요.

```bash
python --version
```

프로젝트와 EscapeBench의 방탈출 실행 코드, 시나리오와 힌트 데이터를 함께 내려받는다. `<프로젝트폴더>`는 저장할 폴더 이름이나 경로로 바꾼다. 위의 빠른 실행에서 이미 내려받았다면, 같은 프로젝트 폴더를 사용한다.

```bash
git clone --recurse-submodules https://github.com/HandsAreTied/EscapeBench-RL.git "<프로젝트폴더>"
cd "<프로젝트폴더>"
```

이후 명령은 `README.md`가 있는 프로젝트 폴더에서 실행한다.

### dependency 리스트

| 구분 | 필요한 항목 | 용도 |
|---|---|---|
| 필수 Python 라이브러리 | PyYAML | 행동 기록 재생과 환경 체험 |
| 모델 평가용 Python 라이브러리 | PyTorch, Transformers, PEFT, Accelerate, NumPy, PyYAML, Safetensors, Tokenizers, Hugging Face Hub | 기반 모델과 LoRA Adapter 로딩, 행동 생성 |
| GPU와 CUDA 환경 | NVIDIA GPU, 호환 드라이버, CUDA용 PyTorch | 모델 추론 |
| 파일 준비 도구 | Git, unzip | Git으로 받은 환경 파일 준비, 모델 ZIP 압축 해제 |
| 선택 설치 및 서버 도구 | `uv`, Slurm | 환경 관리, 서버 작업 제출 |
| 개발 및 분석 도구 | Python 표준 `unittest`, Matplotlib | 코드 검사, 결과 그래프 생성 |

평가용 패키지 버전은 [requirements-eval.txt](requirements-eval.txt)에 명시되어 있다.

### 모델 평가용 설치

실험 환경은 Python 3.11, RTX PRO 6000 96GB, PyTorch CUDA 13.0이며 모델 평가는 FP32 연산을 사용하였다. 평가는 직접 실행하거나 Slurm으로 작업을 제출할 수 있다.
(해당 프로젝트는 Slurm 환경에서 수행되었으며, 다른 환경에서는 정상적으로 동작하지 않을 수 있습니다.)

`<환경이름>`을 원하는 이름으로 바꿔 가상환경을 만들고 활성화한다. 생성과 활성화에는 같은 이름을 사용하며, 이후 평가 명령도 같은 터미널에서 실행한다.

```bash
python -m venv <환경이름>
source <환경이름>/bin/activate
pip install torch==2.14.1 --index-url https://download.pytorch.org/whl/cu130
pip install -r requirements-eval.txt
```

### 기록 재생과 환경 체험용 설치

Python 3.11과 PyYAML을 사용하며 GPU 없이 실행할 수 있다.

별도 터미널을 열고 프로젝트 폴더에서 실행한다. `<환경이름>`은 원하는 이름으로 바꾸며, 모델 평가용 환경도 만들었다면 다른 이름을 사용한다. 아래 환경 하나로 네 방법의 기록 재생과 직접 플레이가 모두 가능하다.

```bash
python -m venv <환경이름>
source <환경이름>/bin/activate
pip install PyYAML==6.0.1
```

## 모델 다운로드와 실행 방법

- [학습 모델 평가](#학습-모델-평가): 모델이 새로운 행동을 생성하며 방탈출 수행
- [행동 기록 재생과 환경 체험](#행동-기록-재생과-환경-체험): 저장된 행동을 재생하거나 직접 플레이

### 학습 모델 평가

위의 모델 평가용 설치를 마친 뒤 실행한다. 터미널을 다시 열었다면 `<환경이름>`에 설치할 때 정한 이름을 넣어 활성화한다.

```bash
source <환경이름>/bin/activate
```

**모델 준비**

아래 `<...>` 표시는 꺾쇠까지 포함해 원하는 경로로 바꿔주세요. 다운로드와 평가 명령에는 같은 기반 모델 경로를 사용합니다.

| 입력 항목 | 지정할 값 |
|---|---|
| `<기반모델경로>` | 기반 모델을 저장할 폴더 |
| `<모델ZIP경로>` | 다운로드한 `escape_models.zip`의 위치와 파일명 |
| `<압축해제경로>` | Adapter ZIP을 풀 폴더 |
| `<결과저장경로>` | 평가 결과를 저장할 폴더 |

기반 모델을 다운로드한다. 모델 ID와 revision은 제공된 Adapter에 맞춰 지정한 값이다.

```bash
hf download Qwen/Qwen3.5-9B --revision c202236235762e1c871ad0ccb60c8ee5ba337b9a --local-dir "<기반모델경로>"
```

PPO, SFT, SFT+GAIL-PPO를 평가하려면 [학습 모델 다운로드](https://drive.google.com/file/d/1GCgFmdzUoExhkNK4PVwuGNj8cqY4y5To/view?usp=drive_link)에서 `escape_models.zip`을 받아 원하는 위치에 압축을 푼다. Baseline만 평가할 때는 기반 모델만 준비한다.

```bash
unzip "<모델ZIP경로>" -d "<압축해제경로>"
```

압축 해제 후 `<압축해제경로>/escape_models/` 아래에 `ppo`, `sft`, `sft_gail_ppo` 폴더가 생성된다. 이 폴더 이름은 ZIP 내부 구조다. 이미 압축을 풀었다면 해당 위치를 사용한다.

아래에서 평가할 방법의 명령을 선택한다. 각 명령의 기본 평가 조건은 세 환경(1-1, 2-1, 3-2), 시드 1601~1604, 총 12시행, 시행당 최대 2,048행동이다. 평가 범위는 `--games`, `--seeds`, `--turns` 옵션으로 바꿀 수 있으며 자세한 사용법은 아래 평가 옵션 안내를 참고한다.

**Baseline 평가**

```bash
python src/evaluate_escape.py --baseline --base_model_path "<기반모델경로>" --output_dir "<결과저장경로>"
```

**PPO 평가**

```bash
python src/evaluate_escape.py --bundle "<압축해제경로>/escape_models/ppo" --base_model_path "<기반모델경로>" --output_dir "<결과저장경로>"
```

**SFT 평가**

```bash
python src/evaluate_escape.py --bundle "<압축해제경로>/escape_models/sft" --base_model_path "<기반모델경로>" --output_dir "<결과저장경로>"
```

**SFT+GAIL-PPO 평가**

```bash
python src/evaluate_escape.py --bundle "<압축해제경로>/escape_models/sft_gail_ppo" --base_model_path "<기반모델경로>" --output_dir "<결과저장경로>"
```

평가 설정은 `manifest.json`, 행동 기록은 `events.jsonl`, 결과는 `summary.json`으로 출력 폴더 아래 실행별 디렉터리에 저장된다.

[평가 옵션과 Slurm 실행](docs/REPRODUCING.md#학습-모델-평가) | [학습 실행 안내](docs/TRAINING_SERVER.md)

### 행동 기록 재생과 환경 체험

위의 기록 재생용 설치를 마친 뒤 실행한다. 터미널을 다시 열었다면 `<환경이름>`에 설치할 때 정한 이름을 넣어 활성화한다.

```bash
source <환경이름>/bin/activate
```

재생할 방법을 선택하고 `<환경ID>`와 `<시드>`를 다음 값 중 하나로 바꾼다.

- `<환경ID>`: `game1-1-easy`, `game2-1-easy`, `game3-2-easy`
- `<시드>`: `1601`, `1602`, `1603`, `1604`

**Baseline 기록 재생**

```bash
python scripts/replay_cpu.py --method baseline --game "<환경ID>" --seed <시드>
```

**PPO 기록 재생**

```bash
python scripts/replay_cpu.py --method ppo --game "<환경ID>" --seed <시드>
```

**SFT 기록 재생**

```bash
python scripts/replay_cpu.py --method sft --game "<환경ID>" --seed <시드>
```

**SFT+GAIL-PPO 기록 재생**

```bash
python scripts/replay_cpu.py --method gail --game "<환경ID>" --seed <시드>
```

Enter를 누르면 다음 턴으로 넘어간다. 당시 Plan, Action, 환경의 반응을 확인할 수 있으며 `q`로 종료한다. `--auto`를 붙이면 자동 재생한다.

네 방법의 세 환경과 네 시드를 포함한 총 48개 Trajectory를 제공한다. [상세 재생 옵션](docs/REPRODUCING.md#trajectory-재생)을 참고한다.

직접 플레이하려면 다음 명령을 실행한다. 화면의 번호로 `click(1)`, `move(1)` 등의 Action을 입력하고 `exit`로 종료한다.

```bash
python scripts/play_cpu.py --game "<환경ID>"
```

## 평가 결과

![세 환경의 Progress 비교](results/policy_metrics/progress_summary.png)

진한 선은 시드 4개의 평균, 옅은 선은 각 시드, 음영은 ±1 표준편차다. 탈출한 시행은 이후 평균에서도 마지막 진행도를 유지한다.

환경별 시드 4개의 결과다. 탈출은 성공 횟수/시행 수, Key Steps는 완료한 주요 단계 수, Tools Collected는 누적 수집한 도구 수다. 단계와 도구 수는 평균/전체 수, Progress는 평균 ± 표본 표준편차다. Progress는 전체 단계와 도구 중 완료한 비율로 0~100%다.

| 환경 | 방법 | 탈출 | Key Steps | Tools Collected | Progress (%) |
|---|---|---:|---:|---:|---:|
| 1-1 | Baseline | 2/4 | 23.00/24 | 16.00/16 | 97.50 ± 2.89 |
| 1-1 | PPO | 1/4 | 20.75/24 | 15.00/16 | 89.38 ± 14.77 |
| 1-1 | SFT | 0/4 | 19.50/24 | 14.75/16 | 85.62 ± 12.97 |
| 1-1 | SFT+GAIL-PPO | 0/4 | 19.50/24 | 15.50/16 | 87.50 ± 6.12 |
| 2-1 | Baseline | 3/4 | 21.00/22 | 22.00/23 | 95.56 ± 7.48 |
| 2-1 | PPO | 2/4 | 20.75/22 | 22.00/23 | 95.00 ± 7.34 |
| 2-1 | SFT | 4/4 | 22.00/22 | 23.00/23 | 100.00 ± 0.00 |
| 2-1 | SFT+GAIL-PPO | 3/4 | 21.00/22 | 21.75/23 | 95.00 ± 7.11 |
| 3-2 | Baseline | 0/4 | 14.25/28 | 12.25/20 | 55.21 ± 9.08 |
| 3-2 | PPO | 0/4 | 11.25/28 | 10.00/20 | 44.27 ± 7.68 |
| 3-2 | SFT | 0/4 | 14.25/28 | 12.25/20 | 55.21 ± 10.42 |
| 3-2 | SFT+GAIL-PPO | 0/4 | 13.00/28 | 11.00/20 | 50.00 ± 12.03 |

PPO의 전체 탈출 성공은 3/12로 Baseline의 5/12보다 낮았다. SFT는 2-1에서 4/4 탈출했다. SFT+GAIL-PPO는 SFT보다 첫 힌트 전 Progress가 세 환경 모두 높았지만, 2-1 탈출은 3/4, 3-2의 최종 Progress는 50.00%로 SFT보다 낮았다.

[평가 집계](results/evaluation_summary.json) | [시행별 결과](results/policy_metrics/episodes.csv) | [지표 정의와 행동 분석](docs/POLICY_TRAJECTORY_METRICS.md)

## 보고서와 코드 구성

[PPT 보고서](reports/The_Great_Escape.pptx) | [PDF 보기](reports/The_Great_Escape.pdf)

### 구성 요소

| 구성 요소 | 역할 |
|---|---|
| 방탈출 환경 | 장면, 도구, 퍼즐을 제공하고 행동 결과와 탈출 여부를 확인 |
| 언어 모델 Agent | 현재 상황과 이전 행동을 참고해 계획을 세우고 명령을 선택 |
| 학습 모듈 | Expert demonstration과 Reward를 사용해 Agent를 학습시킴 |
| 평가 및 분석 모듈 | 탈출 성공률, 진행 상황, 도구 사용, 반복 행동과 Reward를 분석 |

### 폴더 구조

- `src/`: Agent, 학습 알고리즘, Reward 및 로그 분석
- `scripts/`: 학습과 평가 실행 스크립트
- `tests/`: CPU 테스트
- `docs/`: 실험 설계와 실행 방법
- `results/`: 평가 결과
