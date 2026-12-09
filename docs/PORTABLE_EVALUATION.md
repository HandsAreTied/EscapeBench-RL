# 배포 Adapter 평가 코드

2026-12-09 기준. Baseline, PPO, SFT, SFT+GAIL-PPO를 `src/evaluate_escape.py`에서 평가한다. 기반 모델은 `Qwen/Qwen3.5-9B`, revision은 `c202236235762e1c871ad0ccb60c8ee5ba337b9a`다.

## 변경 파일

| 파일 | 변경 이유 |
|---|---|
| `src/evaluate_escape.py` | 기반 모델과 Actor만 로딩하는 공통 평가 진입점 |
| `src/escape_eval_bundle.py` | 배포 manifest, Tokenizer, Adapter 구조와 환경 파일 검사 |
| `configs/evaluation_report.json` | 최종 평가의 Prompt, 설정, Tokenizer와 환경 식별 정보 보존 |
| `scripts/run_escape_evaluation.sh` | 공통 실행기를 호출하는 Slurm wrapper |
| `tests/test_portable_evaluation.py` | 학습 파일 독립성, 입력, 샘플링과 종료 처리 검사 |
| `requirements-eval.txt` | 확인한 평가 라이브러리 버전 |
| `README.md`, `docs/REPRODUCING.md` | 모델 준비, 압축 해제, 사전 검사와 실행 명령 |
| `docs/TRAINING_SERVER.md` | 기존 학습 및 서버 평가 안내를 별도로 보존 |
| `docs/PORTABLE_EVALUATION.md`, `docs/portable_evaluation_validation.json` | 변경 내용과 검증 결과 |
| 모델 묶음의 `MODEL_INFO.md` | 새 실행 방법과 검증 범위 반영 |

기존 학습, 재개 및 환경 실행 코드는 수정하지 않았다. 원래의 환경, 입력 구성, 독립 multinomial 샘플러와 행동 실행 함수를 재사용한다. 일부 환경 클래스가 학습 모듈에 정의돼 있어 해당 Python 모듈은 import하지만 학습 상태 복원 함수는 호출하지 않는다.

## 보존한 평가 조건

- `game1-1-easy`, `game2-1-easy`, `game3-2-easy`, seed 1601~1604, 시행당 최대 2,048행동.
- Plan+Action, 최근 10턴, 저장된 Plan과 memo, 50턴 무진전 힌트와 10턴 표시, 새 힌트 첫 노출 시 Reasoning ON.
- 입력 3,840토큰, OFF 출력 256토큰, ON 출력 4,192토큰, temperature 0.7.
- game/seed에서 SHA-256으로 만든 시행별 독립 RNG. `do_sample=False`와 별도 multinomial 샘플러를 함께 쓰는 기존 방식.
- 기존 text model 로더의 BF16 로딩 후 FP32 변환, 기존 EOS/pad 처리와 가중치 로딩 감사.
- 기본 batch 상한12, OFF4/ON2에서 시작하는 자동 batch 조절, 메모리 목표0.82.
- 실제 출구 상태에 따른 탈출 판정과 행동 수 제한. 시간 제한은 `soft_time_limit` 또는 `generation_time_limit`, 미완료 시행은 `censored_time`으로 기록.

## 서버에서 수행한 검증

아래 결과는 업데이트 ZIP과 함께 제공된 서버 검증 기록이다. 현재 자료를 받은 로컬 컴퓨터에서 추론을 재실행했다는 뜻은 아니다. 상세 기록은 [portable_evaluation_validation.json](portable_evaluation_validation.json)에 있다.

1. 네 정책의 CPU 사전 검사. `/mnt/nas`와 원래 프로젝트 자료 경로, `training.pt`, `integrity.json`, `verification.json` 읽기를 차단한 상태에서 성공했다. Python 패키지가 설치된 가상환경 경로만 허용했다.
추가로 완성한 코드 ZIP을 별도 디렉터리에 적용하고 원래 제출 소스 및 NAS 읽기를 Python audit hook으로 차단했다. 명시한 기반 모델 경로와 복사한 묶음만으로 네 정책의 `--check`가 모두 통과했다. 이 검사는 가중치를 로드하지 않았다.

2. 새 회귀 검사9개와 그 안에서 실행한 기존 환경 검사8개 통과. 잘못된 Prompt와 revision, 누락 Adapter, 절대 경로 index를 거부했다. 세 환경의 공식 풀이, 메모, 힌트 전환, 상태 격리, OOM 재시도 RNG 복원, 탈출과 행동 제한 및 시간 제한 구분을 확인했다. 실행기 오류 및 중단 처리는 CPU mock으로 확인했다.
3. 원본 프로젝트와 제출용 코드를 별도 프로세스로 실행해 대표 입력12개를 대조했다. 세 환경의 ON/OFF, 초기 상태 및12번의 memo 행동 이력과 저장된 Plan을 포함했다. Prompt, 입력 토큰 배열, 출력 한도와 RNG seed가 모두 일치했다. 파일 SHA-256은 `9f9064513b7f50a315ebcd67ac187eba558628e5b0fd4023d5cf72f1a267a598`다.
4. Slurm job3694: dev의 RTX PRO 6000 96GB 1장, 1분20초, COMPLETED/0:0. Baseline과 세 Adapter 각각 세 환경 × seed1601 × 2행동으로 총24행동을 생성했다. 각 실행의 summary는 completed, 각 시행은 turn_limit, 학습 업데이트0이었다.
5. 세 Actor 모두 로딩 후304개 텐서의 key, shape와 값이 배포 파일과 정확히 같았다. GAIL은 `default` Adapter만 로딩했다. 네 정책 모두 ON/OFF 합성 입력에서12토큰 생성으로 배치/단독 분포 비교를 통과했다. 이는 실제 게임에서 힌트가 발생할 때까지 진행한 검사가 아니다.

초기 진단3692는 계산 노드의 격리된 임시 폴더 대신 공유 폴더에 기록하기 위해 중단하고3694로 교체했다. 검증 완료 근거는3694다.

검증 재실행 예시:

```bash
ESCAPE_BASE_MODEL=/path/to/qwen_snapshot \
ESCAPE_BUNDLES=/path/to/escape_models \
CUDA_VISIBLE_DEVICES='' python -m unittest discover -s tests -p test_portable_evaluation.py -v
```

모델과 묶음 경로를 지정하지 않으면 로컬 자료가 필요한 검사는 skip한다. `--check` 성공은 실제 모델 로딩 및 추론 성공과 구별한다.

## 확인하지 않은 범위

전체48시행을 재평가하지 않았으며, 짧은 검사로 장기 평가 결과의 동일성을 주장하지 않는다. 다른 GPU, 다른 패키지 조합, Slurm 없는 환경에서의 실제 추론은 검증하지 않았다. GPU에서 전체 탈출이나 장시간 제한 도달은 재현하지 않았고, 해당 판정은 기존 환경 CPU 검사와 종료 처리 mock으로 확인했다.

로컬 기반 모델 전체 가중치의 SHA-256은 검사하지 않는다. snapshot 이름만 일치하면 `declared_not_content_verified`, revision 증거가 없으면 `unverified`로 남긴다. Tokenizer와 모델 구조가 일치한다는 검사와 가중치 출처 증명을 구분한다. 새 실행 manifest에 실제 확인 수준을 기록한다.

## 외부에 필요한 파일

- 기존 제출 저장소의 `src/` Python 모듈과 이번 수정 파일. 코드 ZIP은 기존 제출본에 덮어쓰는 업데이트다.
- `escape_models.zip`의 세 정책 폴더. 각 폴더에 Adapter config/가중치, 학습 manifest와 평가 manifest가 필요하다. Baseline에는 이 묶음이 필요 없다.
- 위 revision의 기반 모델: `config.json`, `model.safetensors.index.json`과 지정된4개 shard, `tokenizer.json`, `tokenizer_config.json`, `chat_template.jinja` 및 snapshot의 Tokenizer 지원 파일. README의 전체 snapshot 다운로드로 준비한다.
- EscapeBench commit `2d42347446a8e9ed4f058fa415d40afa194166a5`의 `src/env/*.py`, 세 평가 YAML, `data/reference/key_log_1-1.txt`, `key_log_2-1.txt`, `key_log_3-2.txt`. reference 파일은 평가 환경의 힌트 자료이며 SFT/GAIL Expert 학습 데이터가 아니다. 정확한13개 파일과 SHA-256은 `configs/evaluation_report.json`의 `environment_sha256`에 있다.
- 위 환경 파일이 이미 포함된 외부 편집용 ZIP을 사용하는 경우 Git submodule 초기화는 생략할 수 있다. Git clone으로 받은 저장소라면 README의 submodule 명령을 실행한다.

PPO, SFT, SFT + GAIL-PPO의 학습된 Adapter는 [학습 모델 다운로드](https://drive.google.com/file/d/1GCgFmdzUoExhkNK4PVwuGNj8cqY4y5To/view?usp=drive_link)에서 `escape_models.zip`으로 제공한다. 압축 해제와 기반 모델 준비, 평가 명령은 [README](../README.md#학습-모델-평가)를 따른다.

## 압축 파일

`escape_evaluation_update.zip`에는 수정한 코드, 설정, 테스트와 문서만 들어 있다. `EscapeBench-RL/` 내용을 기존 저장소 같은 위치에 반영하고, `escape_models/MODEL_INFO.md`는 모델 묶음의 문서에 반영한다. 가상환경, 모델 가중치, 전체 로그, 기존 결과와 PPT는 포함하지 않는다.

`escape_models.zip`은 MODEL_INFO.md 갱신 후 재생성했다. 세 정책의 manifest 및 Adapter12파일은 최초 추출본과 바이트가 동일하다. 원본 NAS 체크포인트는 변경하지 않았다.
