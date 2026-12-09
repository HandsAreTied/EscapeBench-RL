# Qwen3.5-4B LoRA PPO 파일럿

> 2026-11-25 파일 정리: 아래 실행 명령은 프로젝트 루트 기준이다. Python은 `src/`, 테스트는 `tests/`, Slurm은 `scripts/`에 있다. 과거 실험 설정·결과는 당시 기록이다.

2026-11-23 01:56 KST 준비. 실행 담당은 사용자이며 현재 정적 검토만 수행했다. CPU 테스트·GPU backward·A5000 학습 메모리는 미검증이다.

후속 확인(2026-11-23 02:04 KST): 사용자가 테스트 통과를 보고했다. Slurm job275는 A5000에서21초에 COMPLETED/ExitCode0:0이며 NAS `logs/ppo_qwen35/20261123_020146_542e9686`에서 optimizer_steps2, adapter_delta_l2=0.0276281, 체크포인트 저장을 확인했다. GPU 최대 allocated8.426GiB/reserved8.561GiB는 smoke 조건의 실측이다. 본 파일럿은 아직 미실행이며 위 미검증 문구는 준비 당시 기록이다.

## 목적과 비교

game1-1-easy에서 최초 진전 보상으로 실제 퍼즐 진행이 늘어나는지 확인한다. job274의 유효 기준선에서 형식 준수199/200, key_steps2, 도구6개를 관찰했으나 탈출하지 못했다. 새 실험 안에서 학습 전후에 동일한 seed101·202, 각각 최대200턴을 평가한다. 학습은 seed42, 8 updates × 32턴 = 256턴이다. 평가800턴을 포함해 최대1056턴이다. 학습 전후 각각 게임을 초기화하며 평가에는 경사를 계산하지 않는다.

학습 rollout32턴 경계에서는 게임을 이어가고 다음 관찰의 가치를 bootstrap한다. 실제 탈출 시 terminal로 처리하고 새 게임을 시작한다. 일반화 평가가 아닌 같은 게임의 작은 파일럿이다. 실패·형식 준수·이동 증가만으로 성공/실패 원인을 단정하지 않는다. 현재 비정상 완료 우회 경로는 구현하지 않았다.

## 모델과 설정

- Qwen/Qwen3.5-4B revision851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a. BF16 텍스트 전용 Qwen3_5ForCausalLM, SDPA, 현재 PyTorch DeltaNet fallback.
- non-thinking, 출력256토큰, 문맥4096, 최근 이력10턴, temperature0.7, top_p1, top_k0, repetition_penalty1. 종료 토큰248044와248046을 모두 사용한다. 프롬프트는 수정 후 기준선 실행기와 같다.
- job274의 문맥 한도8192와 달리 A5000 초기 학습 한도는4096이다. 이 때문에 job274를 새 전후 평가로 대체해 해석하지 않는다. 새 before/after는 서로 같은4096이다.
- LoRA rank8, alpha16, dropout0. 일반 attention의 q/k/v/o와 DeltaNet의 in_proj_qkv/z/b/a 및 out_proj를 모두 대상으로 한다. 32개 층의 대상 수를 검사한다. 원본 가중치는 동결하고 disable_adapter로 reference 정책을 공유한다.
- 선형 value head는 FP32, 0으로 초기화. 정책LR1e-5, value LR1e-4, AdamW eps1e-5, weight_decay0.
- PPO epochs2, minibatch4턴, 실제 forward/backward는1턴씩 수행한 뒤 토큰 수로 가중해 경사를 누적한다. clip/value_clip0.2, value_coef0.5, gamma0.99, lambda0.95, sampled reference KL 계수0.01, target KL0.02, grad norm1. 비재진입 gradient checkpointing을 사용한다.
- PPO 손실은 생성 토큰에만 적용한다. 게임 보상은 마지막 생성 토큰에 놓고 GAE로 앞선 선택에 전달한다. 프롬프트 토큰에는 손실을 주지 않는다.

## 환경 보상

공통 escape_rewards.py를 유지한다. 최초 도구 획득 +0.1, 최초 퍼즐 상태 전이·유효 조합 +0.2, 출구 상태로 확인한 실제 탈출 +10, 형식/대상 오류 -0.05. 여러 성분이 동시에 발생하면 합산한다. 같은 진전의 반복 수령을 막으며 정상 형식 자체, 이동, 무효과 행동은0이다. 내부 엔진 결함은 감점하며 계속 학습하지 않고 중단한다.

프롬프트에는 보상 수치·숨겨진 상태·정답을 추가하지 않는다. 쉬운 보상 수집에 머무르는 문제 등은 남으므로 보상 해킹이 불가능하다고 주장하지 않는다. before/after의 보상과 key_steps·도구·오류·실제 탈출을 별도로 비교한다.

## 사용자가 실행할 명령

CPU 검증과 A5000 GPU 동작 검증:

```bash
cd /home/jaehyun/RL_Project
PYTHONPATH=src:tests qwen35_env/.venv/bin/python -m unittest -v test_escape_qwen35 test_escape_ppo_qwen35 && \
sbatch --time=00:20:00 scripts/run_escape_ppo_qwen35.sh --smoke
```

smoke는 전후 각2턴·학습2턴,1 update,출력64토큰/문맥2048이다. 성능 측정이 아니라 실제 backward·어댑터 변화·저장을 확인한다. 업데이트가0회이거나 어댑터 변화가0이면 실패 종료한다. 짧은 검증 통과만으로 긴 문맥의 메모리 적합성을 보장하지 않는다.

smoke가 COMPLETED/ExitCode0:0이고 summary의 reason=completed, optimizer_steps>0, adapter_delta_l2>0을 확인한 뒤 본 파일럿을 제출한다. 본 파일럿은 smoke 어댑터를 이어 쓰지 않고 원본 모델에서 시작한다.

```bash
cd /home/jaehyun/RL_Project
sbatch scripts/run_escape_ppo_qwen35.sh
```

기본 Slurm 자원은 a5000 GPU1, CPU2, 시스템RAM48GB, 최대2시간이다. 2시간은 예상 소요 시간이 아닌 작업 상한이다. A5000에서의 PPO 실측은 아직 없다. a6000으로 자동 변경하거나 실패 작업을 자동 재제출하지 않는다.

## 기록

NAS `/mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35/RUN_ID/`에 manifest, events.jsonl, summary, 매 업데이트 LoRA 어댑터·value head·optimizer/RNG와 rollout/GAE를 저장한다. 코드·게임·환경 소스·전용 uv.lock을 source에 복사하고 해시를 기록한다. `checkpoint` 이벤트가 나온 디렉터리를 완성된 체크포인트로 본다. 재개 CLI는 아직 제공하지 않는다.

콘솔은 `/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_qwen35_JOBID.out` 및 `.err`. 이벤트에 실제 입력/출력 토큰, 행동, 환경 반응, 보상 성분, 실제 탈출, 손실/KL/gradient/어댑터 변화가 남는다. summary는 정상 종료·예외·처리 가능한 중단 시 저장한다. SIGKILL 등 강제 종료에서는 마지막 체크포인트와 남아 있는 로그를 확인해야 한다.

기존 DeepSeek PPO의 정책 확률·GAE·업데이트 함수만 재사용한다. Qwen의 모델 로더·프롬프트·EOS·반응 파서·평가 루프는 별도로 연결했다. CPU 검증에는 작은 무작위 Qwen3.5 혼합 attention 모델의 양쪽 LoRA 경사, reference 동결, 확률 정렬, checkpoint 복구와 실제 환경 보상 로그 연결을 포함한다. 실제4B 가중치는 CPU 테스트에서 로드하지 않는다.
