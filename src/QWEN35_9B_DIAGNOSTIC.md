# Qwen3.5-9B 짧은 GPU 진단

> 2026-11-25 파일 정리: 아래 실행 명령은 프로젝트 루트 기준이다. Python은 `src/`, 테스트는 `tests/`, Slurm은 `scripts/`에 있다. 과거 실험 설정·결과는 당시 기록이다.

사용자가 다운로드부터 짧은 GPU 진단까지 수행하도록 승인했다. 기존 4B와 LoRA 결과를 보존하고 별도 실행기로 원본 9B를 동결 평가한다. 전체 게임과 PPO는 실행 범위 밖이다.

## 모델과 검증

- 모델: `Qwen/Qwen3.5-9B`
- 고정 revision: `c202236235762e1c871ad0ccb60c8ee5ba337b9a`
- 전체 16파일 19,329,393,661bytes, 가중치 4shards 19,306,310,880bytes.
- `download_qwen35_9b.py`: 공식 고정 revision 메타데이터와 전체 파일 크기/해시 대조(LFS SHA256, 일반 파일 Git blob SHA1), safetensors 인덱스/키 대조, CPU 설정/토크나이저/non-thinking 템플릿 확인.
- 기존 `qwen35_env` 사용. 패키지 변경 없음. 결과는 NAS `logs/qwen35_9b`에 보존.

## 입력 및 판정

원본4B+memo job562의 `20261124_185111_2f1494cc` 로그에서 두 공개 단서가 모두 포함되고 정답 문자열은 없는 금고 입력 시점 중 최초 3개를 선택한다. 최소100턴 간격을 적용해 turn1014/1117/1218을 선택했다. 각 시점의 `input_messages`를 변경 없이 사용하며 seed202/203/204별 한 행동, 총9개 출력을 얻는다. 기존4B의 해당 행동은 각각 input(AMDG,1), input(A=4,1), input(4129,1)로 모두 실패했다.

BF16 텍스트 가중치, SDPA, non-thinking, context4096, max_new_tokens256, temperature0.7, top_p1, top_k0. 로더의 누락/불일치/예상 외 키/오류가 하나라도 있으면 중단한다. LoRA/학습 업데이트는 없다. 입력을 자르지 못하게 검사한다.

생성 후 원본 게임을 CPU에서 해당 행동 직전까지 재생하고 모델이 출력한 행동을 실행해 실제 금고 상태를 판정한다. 연구자가 계산한 답은 테스트 및 사후 판정에만 사용하고 모델 입력에는 주입하지 않는다. memo()도 유효한 선택이지만 단일 행동 진단이므로 후속 조회 내용까지 생성하지 않는다.

이 표본은 실패 구간을 선택한 병목 진단이며 전체 게임 성공률 또는 일반적인9B 대4B 우월성의 추정치가 아니다. 4B를 같은 세 seed로 새로 돌리는 통제 비교도 아니다.

## 실행

CPU: `PYTHONPATH=src:tests qwen35_env/.venv/bin/python -m unittest -v test_qwen35_9b_diagnostic.py`

입력 준비: `qwen35_env/.venv/bin/python src/diagnose_escape_qwen35_9b.py --prepare_only`

GPU: `sbatch scripts/run_diagnose_escape_qwen35_9b.sh --cases CASES_JSON --verification VERIFICATION_JSON`

dev/QoS dev, GPU1/CPU2/RAM64G/15분 제한. manifest·소스 사본/해시·입력/출력 token IDs·실제 엔진 판정·GPU 메모리 peak를 NAS에 기록한다.

## 진행 기록

- 2026-11-24 23:42 KST: 최초 다운로드가 완료 전 SIGTERM(143)로 종료되어 캐시를 이용해 재개. 종료 신호의 발생 원인은 미확정. 다운로드/CPU 검증/GPU 결과는 후속 기록한다.

- 2026-11-24 23:50 KST: 다운로드/전체16파일해시/4shard인덱스/CPU토크나이저 검증 완료. 검증 기록 `logs/qwen35_9b/download_20261124_234330/verification.json`, 재개부터388.9초. CPU8개 통과(1.520초), shell/구문검사 통과. 실제9B 토크나이저로 세 입력의 prompt SHA256이 기존4B와 같고 길이2888/2859/3034토큰임을 확인했다. 입력 파일 `logs/qwen35_9b/cases_20261124_234409/cases.json`. dev job614 제출 후 RUNNING, 결과 확인 중.

## 최종 결과

2026-11-24 23:52 KST 확인. 사용자 승인 범위인 다운로드 → 파일 검증 → 별도 실행기 → CPU 테스트 → 짧은 dev GPU 진단을 완료했다. 기존4B/LoRA/원본 EscapeBench와 패키지는 변경하지 않았다. 전체 게임이나 PPO는 실행하지 않았다.

- 고정 모델: Qwen/Qwen3.5-9B, revision c202236235762e1c871ad0ccb60c8ee5ba337b9a. 캐시 `/home/jaehyun/.cache/huggingface/hub/models--Qwen--Qwen3.5-9B/snapshots/c202236235762e1c871ad0ccb60c8ee5ba337b9a`.
- 전체16파일 19,329,393,661bytes(19.33GB), 가중치4shards 19,306,310,880bytes. 공식 메타데이터 대비 크기/해시(LFS SHA256·Git blob SHA1), 가중치 인덱스/헤더, CPU 설정/토크나이저/non-thinking 템플릿 검증 완료. 검증 기록 `logs/qwen35_9b/download_20261124_234330/verification.json`. 최초 다운로드는 SIGTERM(143)로 중단됐으나 재개 후388.9초에 다운로드와 검증을 완료했다. 최초 종료 신호의 원인은 미확정이다.
- 전용 파일: `qwen35_9b_config.py`, `download_qwen35_9b.py`, `diagnose_escape_qwen35_9b.py`, `scripts/run_diagnose_escape_qwen35_9b.sh`, `test_qwen35_9b_diagnostic.py`, `QWEN35_9B_DIAGNOSTIC.md`. CPU8개 통과(1.520초), shell/구문검사 통과. CPU 근거 `logs/validation/qwen35_9b_cpu_20261124.log`.
- 진단 입력: 원본4B job562의 turn1014/1117/1218에서 기록된 input_messages 그대로, seed202/203/204별1행동씩 총9개. 두 공개 단서는 있지만 정답 문자열은 없는 시점을 선택했다. 실제9B 토크나이저의 프롬프트 SHA256/토큰길이2888·2859·3034가 기존4B 기록과 일치한다. 입력 파일 `logs/qwen35_9b/cases_20261124_234409/cases.json`.
- dev job614: 2026-11-24 23:50:35~23:50:51 KST,16초,COMPLETED/0:0. GPU1/CPU2/RAM64G/15분제한. RTX PRO6000 Blackwell Max-Q 96GB. 조회 시 본인 squeue가 비어 GPU 반납을 확인했다.
- BF16 텍스트 모델 8,953,803,264파라미터, 학습가능0, LoRA없음/PPO0. 로더 누락/예상 외/불일치 키/오류 모두0. non-thinking, context4096, 출력256, temperature0.7/top_p1/top_k0.
- 결과: 형식유효9/9, 금고 열림1/9(turn1117 seed204, input(4713,1)), 오답입력3회, memo()5회. 성공 출력은 원본 게임 CPU 재생 상태에서 실제 금고 열림과23/24로 확인했다. 메모는 후속 턴까지 평가하지 않았다.
- 추론 시간0.396~1.369초/행동(중앙값0.426초). PyTorch 최대 할당17.524GiB/예약18.209GiB. CUDA 전체 프로세스 사용량이나 학습 VRAM을 뜻하지 않는다. 선택적 causal_conv1d/flash-linear-attention 부재로 PyTorch 대체 구현 경고가 있었으나 오류 이벤트0으로 완료했다.
- NAS 결과 `logs/qwen35_9b/diagnostic_20261124_235038_f18123e1`에 manifest/summary/events/입력·출력token IDs/소스사본·해시를 보존했다. 콘솔은 `logs/llm/qwen35_9b_diag_614.out`와 `.err`다.

해석: 9B가 기존 실패 입력 중 하나에서 단서를 조합해 금고를 여는 행동을 출력할 수 있음을 확인했다. 5개 출력은 메모 조회를 선택했다. 실패 구간을 선택한 소수의 단일 행동 진단이므로 1/9를 전체 게임 성공률로 해석하지 않는다. 4B를 같은 세 seed로 재실행한 비교도 아니다. 전체 게임의 탐색/반복/탈출 개선, LoRA/PPO 메모리, A5000 실제 동작은 아직 미검증이다. 다음 후보는 원래 프롬프트+memo+동일 힌트 조건의9B 전체 게임 동결 추론이며 본 실행은 사용자 담당이다.
