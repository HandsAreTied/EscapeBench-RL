# SFT + GAIL-PPO

## 최종 학습 및 평가 — 2026-12-08

SFT 초기 정책에서 총 64회 PPO 업데이트와 16,384행동 수집을 완료했다. 최종 동결 평가는 3환경과 4시드의 12시행으로 수행했으며 탈출은 1-1 0/4, 2-1 3/4, 3-2 0/4다. 평균 Progress는 87.50%, 95.00%, 50.00%다.

[네 방법 비교](POLICY_TRAJECTORY_METRICS.md), [PPT 보고서](../reports/The_Great_Escape.pptx), [CPU 재생](REPRODUCING.md#trajectory-재생)에 결과를 통합했다. 명령의 `--method gail`은 이 SFT+GAIL-PPO 평가 기록을 뜻한다.

목적: Train 시범과 정책의 행동에서 판별자가 학습한 신호로, SFT 정책의 탐색·도구 사용을 개선할 수 있는지 확인한다. 테스트 환경 3-2는 정책/판별자 학습에 사용하지 않는다.

## 방법과 비교 조건

이 실행기는 **특징 기반 transition-GAIL 변형 + PPO**다. 원 GAIL의 TRPO 및 원시 상태-행동 입력을 그대로 재현한 것은 아니다. 공개 관찰과 행동, 행동 후 공개 피드백을 24개 특징으로 압축한다. 방/물체 이름, 정답 문자열, Plan/Reasoning 문체, 토큰 수, 내부 주요 단계 수, 실제 탈출 플래그는 판별자 입력에서 제외한다. 이름은 과거 방문/대상 일치 판단에만 사용한다. 별도의 9B Reward Model은 없으며 CPU 833-parameter MLP(24→32→1)를 사용한다.

입력 특징: 명령 7종, 공개 항목/출구/가방 수, 방문·동일 관찰·같은 관찰에서의 동일 행동/실패 이력, 관측한 이동 목적지/대상 재방문, 공개 목록상 대상 유효성, 동일 도구 craft, 이동/성공/실패/수집/craft 공개 피드백, 동일 피드백 반복. 번호 변경에 대한 완전한 의미 동등성을 보장하지 않으며 자유 텍스트의 의미를 이해하는 평가기는 아니다. 같은 관찰·같은 명령의 반복은 공개 관찰이 바뀌면 별도 상황으로 취급한다.

Expert: `expert_demonstrations/20261203_151905`의 Train 두 게임. **A: 111+81=192행동 학습**, **B: 108+87=195행동 판별자 검증**. B는 판별자 가중치 학습/모델 선택에 사용하지 않는다. 초기 SFT 정책은 A/B 모두 이미 학습했으므로 B는 정책 미노출 검증 자료가 아니다. 136개 교정쌍은 완주 분포와 혼합하지 않는다. 모든 입력 파일 SHA256을 manifest에 남기며 재개 시 재검증한다.

판별자는 expert=1, 현재 정책=0인 balanced binary cross entropy로 학습한다. 매 PPO 수집분마다 Train 환경별 균등 표집, 32회 AdamW(lr=.001, weight_decay=.01), batch64, gradient clip1. 별도 CPU RNG를 사용한다. 검증 출력은 B의 평균 expert 확률과 학습분/현재 정책의 평균 확률이다. 정책 측 수치는 fit 데이터이므로 검증 정확도가 아니며 점수가 높다는 이유만으로 좋은 행동이라 단정하지 않는다.

```text
SFT로 초기화한 정책이 환경 행동 수집
→ 고정 A시범과 현재 정책 수집분으로 판별자 학습
→ 같은 수집분을 갱신한 판별자로 한 번 재채점
→ 환경 행동 단위 GAE → PPO
→ 다음 수집분
```

판별자 D=Pr(expert), logit=log(D/(1-D)). 학습용 task reward:

`0.1 * clip(logit, -5, 5) + 10 * actual_escape - 0.001`

그 뒤 고정 초기 SFT 참조의 sampled KL 비용 .02를 기존 PPO와 동일하게 적용한다. 기존 potential/repeat 보상은 **학습에서 제외**, 원래 환경 보상은 감사용으로 보존한다. log-odds 사용은 canonical GAIL의 비음수 reward에서 생길 수 있는 상수 생존 보너스를 피하려는 설계 선택이며, 정체/보상 악용을 방지한다는 보장은 아니다. 계수는 실험 초안이지 최적값이 아니다. 반환값을 자동 정규화하거나 오류행동의 advantage 부호를 강제로 바꾸지 않는다.

SFT actor와 고정 SFT KL 참조, 새 critic/optimizer, Plan/memo/힌트/Reasoning, LoRA r8/FP32는 기존 SFT+PPO와 동일. 기본 Train2환경×4seed×32행동=256행동마다 PPO,64주기=16384행동. 진단은 두 환경×seed2701×8행동×2주기=32행동으로 **판별자/PPO 교대 갱신 2회**를 검증한다. 실제 탈출 성능은 별도의 동결 평가로 검증한다.

## 보존·복구

새 실행기/보상/프로토콜이며 기존 파일은 변경하지 않는다. 단계 로그의 reward는 환경 감사 점수, rollout의 reward는 재채점한 GAIL task reward이고 learning_reward는 KL까지 반영한 값이다. 각 rollout에는 environment_reward, gail_features/logit/version, 최종 reward_components를 남긴다. update 로그에 discriminator 통계를 기록한다.

원자적 checkpoint 안에 actor, 고정 참조, critic, PPO optimizer/RNG, 환경·부분 rollout과 함께 판별자/optimizer/전용 RNG/공개 이력을 저장한다. ready 재개는 판별자를 중복 학습하지 않는다. 판별자 학습 도중 중단은 이전 상태로 롤백하며 PPO 도중 중단은 저장된 ready 경계에서 재시작한다. 종료/시간제한 bootstrap과 행동별 동일 가중치는 기존 PPO를 따른다.

dev 구간 실행은 총64주기 목표를 유지하며 soft50/hard55분으로 제한할 수 있다. 안전 체크포인트를 남긴 시간 제한/중단은 `resumable_stop`으로 프로세스를 정상 종료하지만 summary의 reason을 completed로 바꾸지 않는다. 불완전하거나 안전하지 않은 경계 및 미완료 smoke는 계속 실패 처리한다. 원래 예산의 나머지는 resume으로 이어간다.

## 검증 및 명령

2026-12-06 CPU 테스트 13개 통과. 실제 Train 시범 4개 파싱·경로 단위 분할, 비공개 정보/정답/문체 특징 제외, 미판정 반복 구별, 판별자 실제 갱신과 B 미사용, Test 거부, 전용 RNG 격리, 중단 롤백, 작은 실제 Qwen의 actor/critic 갱신과 SFT 참조 고정, 부분/ready 재개 및 다음 PPO 결과 일치, 2주기 전체 수집·갱신·저장을 확인했다. GPU 계측과 생성만 대체한 CPU 루프 검증은 실제9B GPU 실행 검증이 아니다.

근거: `/mnt/nas/jaehyun/RL_Project/logs/analysis/gail_cpu_20261206/cpu_tests.log`. 같은 폴더의 `smoke2770_scoring.json`은 기존16행동으로 판별자를 학습하고 그 행동들을 다시 채점한 연결 확인용 예시다. 수집 +.0325, 반복 대상 오류 -.0375~-.0577이지만 독립 검증이나 정책 개선 증거로 해석하지 않는다.

2026-12-06 GPU 진단2784 통과: dev,00:42:21~00:44:46 KST,2분25초,COMPLETED/0:0. 실제9B32행동·판별자/PPO각2주기·pending0,고정참조/판별자/actor정확저장 및 독립checkpoint검증 완료. run=`sft_gail_ppo_smoke/20261206_004224_a47ca363`. 이후 dev 안전 중단의 exit 처리만 보완했고 CPU14개 통과(`cpu_tests_timeslice.log`). 진단의 당시 소스는 run/source에 보존되며 본 학습은 이 진단 checkpoint에서 재개하지 않고 원래 SFT에서 시작한다.

CPU:

```bash
cd /home/jaehyun/RL_Project
PYTHONPATH=src:tests qwen35_env/.venv/bin/python -m unittest discover -s tests -p test_escape_gail.py -v
qwen35_env/.venv/bin/python src/train_escape_gail.py train --check --smoke --train_seeds 2701
```

GPU 진단(사용자 제출, dev 한 장, 1시간 제한):

```bash
sbatch -p dev --qos=dev --time=01:00:00 scripts/run_escape_gail.sh \
  --smoke --train_seeds 2701 --soft_minutes 50 --hard_minutes 55 \
  --log_dir /mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/sft_gail_ppo_smoke
```

통과 기준: summary completed/2updates/32actions/pending0, 판별자 2회와 실제 actor 갱신, `gail_ppo_smoke_passed`. CPU 검증은 GPU 완료를 대신하지 않는다.

본 학습/재개/최종 평가(진단 통과 후):

```bash
sbatch scripts/run_escape_gail.sh
sbatch scripts/run_escape_gail.sh resume --checkpoint /RUN/checkpoints
sbatch scripts/run_escape_gail_eval.sh --checkpoint /RUN/checkpoints
```

Slurm 할당 GPU를 따르며 번호를 강제하지 않는다. 48시간 본 작업 제한은 예상 소요시간이 아니다. 판별자 비용은 작지만 9B rollout/PPO 비용은 남으며 12월7일 내 결과 확보를 보장하지 않는다.

근거: [GAIL 원 논문](https://proceedings.neurips.cc/paper/2016/file/cc7e2b878868cbae992d1fb743995d8f-Paper.pdf), 강의 Ch13. 이 구현의 특징 표현·log-odds·escape 결합은 프로젝트 변형이다.
