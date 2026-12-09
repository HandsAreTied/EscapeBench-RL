# SFT+PPO

## 현재 실험 범위 — 2026-12-08

기존 보상으로 SFT+PPO는 job2770의 16행동, 1회 업데이트 진단까지 수행했다. 이후 본 학습은 SFT+GAIL-PPO로 진행했고 최종 동결 평가까지 완료했다. README의 PPO는 원본 모델에서 학습한 별도 정책이다. 아래 내용은 기존 보상 SFT+PPO 실행기의 설계 및 진단 기록이다.

사용자 확정 명칭: Baseline / PPO / SFT / SFT+PPO. 학습·재개·평가 구현과 신규 CPU 테스트10개를 완료했다. 실제 SFT 체크포인트의 무결성·152개 LoRA 대상 구조 및 이전 PPO와의 설정 일치를 확인했다. GPU 진단2767은 실행됐으나 2행동의 advantage 분산0으로 실패했다. 현재 16행동으로 보완했으며 재검증 대기다.

## 비교 질문

SFT가 만든 수집 진척과 2-1 탈출 능력을 유지하면서 PPO가 다른 정상 과제의 수행을 개선하는가? SFT에서 시작한다고 개선을 보장하지 않는다.

- 초기 actor: SFT2549 `checkpoint_0066` (523행동, optimizer66회).
- 고정 KL reference: 같은 초기 SFT adapter의 독립 사본. 학습 대상에서 제외하며 각 checkpoint에 함께 저장하고 값의 해시를 검증한다.
- 이전 PPO2448은 원본을 actor/reference로 시작했다. '시작 정책을 고정 참조로 사용'하는 규칙은 같지만 actor와 reference 가중치가 모두 SFT로 바뀐다. 초기 actor만 바뀐 엄밀한 단일요인 비교라고 표현하지 않는다.
- SFT optimizer를 이어받지 않는다. PPO optimizer는 비어 있는 상태, critic은 0으로 초기화한다.
- 원본9B FP32, LoRA rank8, 학습 가능한 것은 actor adapter와 critic뿐이다. 원본과 reference는 동결한다.

## 동일하게 유지하는 학습 설정

| 항목 | 값 |
| --- | --- |
| Train / Test | 1-1·2-1 / 3-2 학습 제외 |
| Train seed | 2701–2704, 환경당4개 |
| 수집·업데이트 | 8분기×32행동=256행동마다 PPO, 총64회=16,384행동 |
| PPO epoch / minibatch | 1 / 4행동 |
| actor / critic LR | 1e-6 / 1e-4 |
| gamma / lambda | 0.9998 / 0.95 |
| KL 계수 / target KL | 0.02 / 0.02 |
| clip / value clip | 0.2 / 0.2 |
| 보상 | 실제 탈출 +10, gamma·Phi(next)−Phi(now), 행동당−0.001, 반복조건 추가−0.001 |
| 잠재함수 | Phi=5×주요단계 완료 비율; terminal=0, 시간상한 bootstrap |
| 에피소드 상한 | 2048행동; 종료 후 분기를 초기화해 고정 학습 예산까지 수집 |
| 에이전트 | 기존 Plan+Action, memo(), 50턴 무진척 힌트, 새 힌트 ON4192/OFF256 |

업데이트 주기는 환경 행동 수다. Reasoning 토큰 수로 업데이트 시점을 정하지 않는다. 토큰 평균/행동 평균, GAE, PPO clipping, 시간상한 처리와 adaptive batching을 기존 코드에서 재사용한다. 본 학습은 실제 PPO2448 manifest와 공유 설정 일치를 강제하며 --smoke만 작은 예산을 허용한다.

## 실행 순서

CPU 사전점검:

```bash
cd /home/jaehyun/RL_Project
qwen35_env/.venv/bin/python src/train_escape_sft_ppo.py train --check
```

짧은 GPU 진단 및 1회 실제 PPO 업데이트(Train2환경×seed1개×8행동=16행동):

```bash
sbatch -p dev --qos=dev --time=01:00:00 scripts/run_escape_sft_ppo.sh \
  --smoke --train_seeds 2701 --soft_minutes 50 --hard_minutes 55 \
  --log_dir /mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/sft_ppo_smoke
```

GPU 진단 완료 확인 후 본 학습은 원래 SFT에서 새로 시작한다. 진단 결과 가중치를 재사용하지 않는다.

```bash
sbatch scripts/run_escape_sft_ppo.sh
```

본 학습은 A6000 한 장, CPU4, RAM64G, Slurm48시간 상한이다. 48시간은 예상 소요시간이 아니다. 기존 PPO 학습은24시간46분, 평가17시간33분이었다. 실제 소요시간은 정책의 추론·행동 및 대기 시간에 따라 달라진다. CPU 사전점검은 실제9B GPU 메모리/속도 검증을 대신하지 않는다.

시간상한/중단 후 안전 체크포인트에서 남은 **원래 예산**만 재개:

```bash
sbatch scripts/run_escape_sft_ppo.sh resume --checkpoint /본학습RUN/checkpoints
```

완료 후 Baseline과 같은 3환경×seed1601–1604×최대2048행동 동결 평가:

```bash
sbatch scripts/run_escape_sft_ppo_eval.sh --checkpoint /본학습RUN/checkpoints
```

--checkpoint에는 실제 경로를 넣는다. 체크포인트 디렉터리의 LATEST는 마지막 원자적 저장을 가리킨다. 본 비교에는64회완료·16384행동·pending0을 확인한 최종 정책을 사용한다. 모델 선택에Test결과를사용하지않는다. 평가에는 최종 actor만 로딩하고 학습하지 않는다. 기존 동결 평가의 policy_kind는 frozen_new_ppo_lora이며, 해당 checkpoint manifest의 method=SFT+PPO와 sft_origin이 계보를 구분한다.

평가 결과는 탈출 성공률과 기존 진척 지도·간격 분포·첫 힌트 전 진척·힌트 수·행동 수로 비교한다. 성공 시간은 동일 seed 양쪽 성공을 함께 확인하고 실패2048턴을 탈출 시간으로 취급하지 않는다.

## 검증 범위

작은 실제 Qwen 모델에서 초기 actor=reference≠원본, 수집 경로의 고정 SFT 참조 사용, 실제 PPO에 의한 actor/critic 변화와 원본/reference 불변, reference context 예외 복구, 부분 rollout의 Plan/게임/생성 RNG 보존, ready 경계에서 다음 업데이트의 비트 단위 일치, 최종 actor 단독 동결 평가의 동일 출력을 검증했다. 누락·변경된 참조 체크포인트를 거부한다. 실제 SFT2549 checkpoint_0066도 CPU에서 검증했다.

CPU 검증은 GPU9B 진단 완료를 뜻하지 않는다. dev smoke의 `summary.reason=completed`, `completed_updates=1`, `total_train_turns=16`, `pending_samples=0`, 마지막 `sft_ppo_smoke_passed` 이벤트를 확인한 뒤 본 학습을 시작한다. smoke는 ON/OFF 배치 진단·ON gradient 진단·실제 PPO 업데이트·actor/reference 저장 일치를 포함한다. dev 1시간 안에 완료된다는 보장은 없으며 시간이 부족하면 본 학습으로 바로 넘어가지 않는다.

## GPU 진단2767 결과 및 보완

2026-12-05 20:07:06~20:07:44 KST,38초,FAILED/1:0. ON/OFF 분포와 ON gradient 검사는 통과했다. 두 환경에서 각각1행동을 수집했으나 둘 다 reward=-0.001, 초기 V=0, 참조KL=0이어서 raw advantage=-0.001/std=0, 정규화 advantage=0이었다. optimizer step은1회 발생했지만 actor 변화가0이라 `실제 LoRA 업데이트 없음` 검사가 정확히 실패했다. 진단 통과나 본 학습 완료로 취급하지 않는다.

`--smoke`만 환경별8행동으로 늘렸다. 동일한 비용이 연속돼도 GAE가 후속 행동을 반영할 수 있도록 진단 길이를 늘리는 것이며 보상이나 통과 검사를 완화한 것이 아니다. 본 학습의256행동/64주기와 고정 참조는 그대로다. CPU 회귀 테스트는 기존2표본의 advantage0을 재현하고16표본에서 분산이 생기는지 확인한다. 실제GPU actor갱신/저장통과는재실행으로확인해야한다. 실패체크포인트의소스는원래run/source에보존했으며재개하지않고SFT원본에서새진단을시작한다.
