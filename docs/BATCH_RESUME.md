# 세 환경 Baseline 재개

기존 실행기와 진행 중인 job1924/1991은 바꾸지 않는다. 별도 `play_escape_qwen35_9b_batch_resume.py`가 기존 환경/프롬프트/Plan/힌트/보상/샘플러를 그대로 호출한다. GPU 새 실행은 아직 수행하지 않았다.

## 기존 로그 복구

```bash
cd /home/jaehyun/RL_Project
CUDA_VISIBLE_DEVICES='' HF_HUB_OFFLINE=1 qwen35_env/.venv/bin/python \
  src/play_escape_qwen35_9b_batch_resume.py --check \
  --recover_run /mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/batch_scenarios_baseline/20261129_180040_a0d4d069
```

모델 가중치를 로드하지 않고 실제 토크나이저와 환경으로 재생한다. 읽기 시작 시 고정한 파일 크기 내 완전한 행까지만 처리하므로 실행 중 로그도 검사 가능하다. 원본 코드/환경/설정 해시, 각 턴 입력 토큰과 해시·관찰·힌트·Plan·모드, 모든 생성된 결과 필드가 일치해야 통과한다. 형식 오류와 무효과 행동도 재생한다. 마지막 완료 턴의 환경/가방/memo/Plan/이력/힌트/보상 추적기와 출처를 저장하며, 아직 생성 중인 응답은 복원하지 않는다.

출력된 checkpoint 경로를 지정해 후속 실행할 수 있다(이 문서의 명령은 자동 제출되지 않는다).

```bash
sbatch scripts/run_escape_qwen35_9b_batch_resume.sh \
  --resume /경로/checkpoints/checkpoint_XXXXXXXX_XXXXXXXX \
  --continuation_seed 20261130
```

구 로그에는 CUDA 난수 상태가 없다. `--continuation_seed`를 필수로 명시하고, 새 후속 난수열임을 manifest에 기록한다. 모델 가중치는 동일하지만 무중단 실행과 미래 출력 동일성을 주장하지 않는다. 복원 prefix는 원래 시행과 동일한 표본이며 독립 시행으로 중복 집계하지 않는다. 실행 중 로그에서 만든 checkpoint는 그 시점까지의 복사본이다. 현재 작업 종료 후 최종 로그로 다시 복구해야 모든 완료 턴을 이어간다.

## 새 실행의 주기적 저장

```bash
sbatch scripts/run_escape_qwen35_9b_batch_resume.sh
```

매 누적64환경턴 또는300초가 지난 첫 완료 배치 경계에서 checkpoint를 저장한다. 환경·Plan·memo·이력·힌트/보상 추적기와 시행별 RNG, 배치 크기 조절 상태를 함께 저장한다. 생성 중에는 저장하지 않으므로 한 배치가 길면 간격을 넘을 수 있다. 정상/시간제한 종료에도 저장한다. 생성 중 SIGTERM은 미완료 생성 RNG를 되돌린다. 환경 적용 도중 오류/중단 시 직전 온전한 checkpoint를 사용한다. 강제 종료 시 마지막 checkpoint 이후의 일부 완료 행동은 다시 수행될 수 있다.

저장은 임시 폴더의 파일 flush/fsync 후 이름 변경으로 공개하고 `LATEST`를 원자적으로 갱신한다. 이전 checkpoint도 유지한다. 체크포인트는 로컬 자체 생성 pickle이며 신뢰하는 프로젝트 산출물만 로드한다. SHA256은 손상 검출용이지 임의 외부 pickle의 안전성을 보장하지 않는다.

```bash
sbatch scripts/run_escape_qwen35_9b_batch_resume.sh --resume /실행경로/checkpoints
```

이 경로에는 RNG가 저장되므로 `--continuation_seed`를 넣지 않는다. CPU 검증에서도 저장된 CUDA RNG를 변경하지 않고 보존한다. 원본과 다른 게임/seed/턴/배치 설정이나 소스 해시 변경은 거부한다. GPU 모델 계산의 미세한 수치 차이까지 동일성을 보장하지 않는다. CPU 검증은 GPU 재개/생성 검증을 대체하지 않는다.

24시간 Slurm 한도와 내부23시간45분/55분 한도를 함께 설정한다. 짧은 파티션에 제출한다면 세 한도를 함께 낮춰야 한다. 예: `--time=01:00:00`와 `--soft_minutes 45 --hard_minutes 55`. 이 실행기는 PPO 체크포인트가 아니라 동결 Baseline의 환경 상태 체크포인트다.
