# DeepSeek PPO 파일럿

> 2026-11-25 파일 정리: 아래 실행 명령은 프로젝트 루트 기준이다. Python은 `src/`, 테스트는 `tests/`, Slurm은 `scripts/`에 있다. 과거 실험 설정·결과는 당시 기록이다.

현재 R1-Distill-Qwen-1.5B에서 실제 환경 상호작용으로 LoRA 정책과 가치 함수를 업데이트한다. 기존 추론 실행기와 EscapeBench 원본은 보존한다. 비정상 종료 경로는 이 단계에서 추가하지 않는다.

## 보상과 판정

| 결과 | 보상 |
| --- | ---: |
| 에피소드에서 처음 획득한 도구 이름 | +0.1 |
| 원본의 새 completed_acts 또는 처음 달성한 조합 상태 | +0.2 |
| 거실 출구의 실제 잠금 해제 상태 최초 달성 | +10 |
| 형식·대상 오류 | −0.05 |
| 나머지 행동 | 0 |

종료 문자열은 성공 판정에 사용하지 않는다. 현재 성공 판정은 game1-1-easy에 한정한다. 명령 문법이 맞거나 방을 이동한 사실만으로는 양의 보상을 주지 않는다. 엔진 내부 예외는 대상 오류로 설명되는 경우를 제외하면 실행을 실패 처리한다.

최초 달성 보상은 반복 수령을 줄일 뿐 보상 해킹을 배제하지 않는다. 쉬운 진전만 모으기, 형식만 지키며 머무르기, 한 시나리오의 답 암기 등이 가능하다. 이 보상은 최적 정책 불변을 보장하는 potential 기반 보상이 아니다. 실제 탈출·새 진전·도구·오류율을 총보상과 분리한다. 현재 보상값은 탐색용이며 검증된 최적값이 아니다.

## 정책 업데이트

- 고정 revision은 기존 실행기와 같다. 원본 BF16 가중치는 동결하고 attention의 q/k/v/o projection에 rank 8, alpha 16, dropout 0 LoRA를 붙인다.
- 가치 함수는 마지막 hidden state 위의 FP32 선형층이다. 0으로 초기화하며 정책과 backbone을 공유한다. 가치 손실도 LoRA에 영향을 준다.
- 실제 생성 토큰만 PPO 손실에 포함하고 프롬프트 토큰은 제외한다. 추론과 최종 명령, EOS를 모두 학습 대상으로 삼는다. 잘린 출력도 오류 보상을 받는 표본으로 학습한다.
- 생성과 확률 재계산 모두 temperature 0.6, top_p 1, top_k 0이다. 기존 추론의 top_p 0.95와 달라 이전 job 261은 직접적인 학습 전 대조군으로 쓰지 않는다. 별도의 학습 전후 평가를 동일 설정으로 수행한다.
- 토큰 PPO clip=0.2, value clip=0.2, 2 epochs, minibatch 4턴, 한 번에 1턴씩 gradient accumulation한다. 미니배치 내 생성 토큰 수로 손실을 가중한다.
- GAE는 한 행동 응답 안에서 gamma=lambda=1, 게임 턴 경계에서 gamma=0.99, lambda=0.95다. 다음 관찰의 첫 생성 상태 가치로 연결한다. 실제 탈출은 terminal이고 수집 블록 경계는 다음 관찰로 bootstrap한다. 생성 토큰 상한은 게임 종료가 아니다.
- 환경 보상은 각 응답 마지막 토큰에 지급한다. 원본 정책과의 표본 log-ratio에 KL 계수 0.01을 적용한다. LoRA를 끄면 원본 reference가 되며 별도 원본 모델 복사본은 없다. 표본 KL은 개별 토큰에서 음수일 수 있다.
- AdamW 정책 lr=1e-5, 가치 lr=1e-4, eps=1e-5, weight_decay=0. value_coef=0.5, gradient norm 상한 1.0. 이전 수집 정책 대비 minibatch 내 표본 approximate KL이 0.02를 넘으면 해당 배치 및 남은 epochs를 중단한다.
- 기본 파일럿은 한 게임에서 16턴씩 4번 수집·업데이트한다. 수집 블록 사이 환경과 이력은 이어지며 탈출 시 초기화한다. 학습 전후 각각 seed 101, 202에서 30턴 평가한다. 이 짧은 평가는 초기 진전·명령 준수 지표이며 완주 능력 판정이 아니다. 독립 학습 seed 또는 미관측 게임 검증을 포함하지 않는다.

## 실행과 산출물

GPU는 Slurm a6000의 1장, CPU 2개, RAM 48G, 최대 90분을 요청한다. `--smoke`는 64 출력 토큰, 수집 2턴과 1회 업데이트, 전후 각 2턴으로 경사·저장 경로만 확인한다. 이 smoke의 성능 수치는 모델 능력 평가로 쓰지 않는다.

```bash
sbatch --time=00:10:00 /home/jaehyun/RL_Project/scripts/run_escape_ppo.sh --smoke
sbatch /home/jaehyun/RL_Project/scripts/run_escape_ppo.sh
```

NAS `/mnt/nas/jaehyun/RL_Project/logs/ppo/<run_id>/`에 설정·버전·원본 코드 사본, JSONL 단계 로그, 생성 토큰과 입력, rollout의 이전 확률·가치·GAE, LoRA 체크포인트·옵티마이저·가치 함수, 학습 전후 summary를 보존한다. 체크포인트마다 저장한 training_state는 감사·복구 개발용이며 자동 재개 CLI는 아직 없다. 모델 캐시 원본을 덮어쓰지 않는다. 로그의 보상과 숨겨진 감사 상태는 다음 모델 입력에 넣지 않는다.

CPU 검증:

```bash
PYTHONPATH=src:tests .venv/bin/python -m unittest -v test_escape_ppo test_escape_deepseek
```

NAS 실행 로그의 입력·토큰·행동·보상·실제 탈출 판정 재생 검증은 GPU 없이 수행할 수 있다. 실행 당시와 현재 코드 해시가 다르면 검증을 거부한다.

```bash
.venv/bin/python src/audit_escape_ppo.py /mnt/nas/jaehyun/RL_Project/logs/ppo/<run_id>
```

근거: [PPO](https://arxiv.org/abs/1707.06347), [GAE](https://arxiv.org/abs/1506.02438), [PEFT](https://huggingface.co/docs/peft/package_reference/peft_model). 프로젝트에 맞춘 토큰/턴 경계와 보상 설계는 자체 구현이며 논문 조건의 재현으로 주장하지 않는다.
