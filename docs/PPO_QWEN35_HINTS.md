# Qwen3.5 제한적 힌트 보조 PPO

> 2026-11-25 파일 정리: 아래 실행 명령은 프로젝트 루트 기준이다. Python은 `src/`, 테스트는 `tests/`, Slurm은 `scripts/`에 있다. 과거 실험 설정·결과는 당시 기록이다.

2026-11-23 03:35 KST 준비. 사용자가 승인한 다음 파일럿이며 코드와 테스트를 작성하고 정적 검토만 했다. 수정 후 CPU 테스트·GPU smoke·본 실험은 사용자 실행 전이다.

후속 확인(03:48 KST): GPU smoke job278은34초에 COMPLETED/ExitCode0:0. 학습8턴/2에피소드,힌트4턴,평가 힌트0턴,optimizer8회,adapter_delta_l2=0.0634201,checkpoint_001 저장을 확인했다. NAS run은 `20261123_034720_d5821551`이다. CPU 원문 로그는 확인하지 못했으며 제공한&&명령 그대로라면 CPU 테스트 성공 뒤에 제출됐다는 조건부 추론이다. 위 미실행 문구는 준비 당시 기록이고2048턴 본 실험은 아직 관찰되지 않았다.

## 목적과 설정

본 실험 결과(2026-11-23 15:22 KST 확인): job279는03:51:49~05:57:06,2시간5분17초에 COMPLETED/ExitCode0:0. NAS run `20261123_035159_75372999`에서2048학습턴·64업데이트·전후 각1024평가턴과최종 checkpoint_064를 확인했다. 실제 optimizer702회이며50업데이트가KL 기준으로 내부 반복을 조기 중단했다. 무힌트 탈출은전후0/2이며 key_steps합4→9,도구9→12,대상오류332→36,이동551→801이다. 오류 이벤트는 없다. 실행 완료와탈출 성공을 구분한다.

이전 job276은256턴을 한 게임에서 학습했고, 무힌트 전후 평가에서 오류는 줄었지만 실제 탈출은0/2→0/2였다. 다음은 성공적인 문제 해결 경험을 더 확보하기 위한 파일럿이다. 힌트와 학습량을 함께 바꾸므로 결과 차이를 힌트만의 효과로 해석하지 않는다.

- 모델·LoRA·생성·보상·PPO 계수는 PPO_QWEN35_PILOT.md의 설정을 유지한다. 이전 checkpoint008을 이어 학습하지 않고 같은 원본 Qwen3.5-4B에서 시작한다.
- 학습 seed42,64 updates×32턴=총2048턴. 에피소드당 최대512턴이고 실제 탈출 또는512턴에서 새 게임으로 리셋한다. 모두 시간 제한까지 가면4개 에피소드이며 일찍 탈출하면 더 많은 에피소드가 생긴다.
- 전후 평가 각각 seed101·202×최대512턴=1024턴. 둘 다 힌트 없이 새 게임에서 시작한다. 전체 최대4096턴 중 정책 학습용 데이터는2048턴이다. 이는 같은 게임의 평가이며 보지 않은 게임에 대한 일반화 검증은 아니다.
- 기본 실행기 자체의 기존 기본값(8업데이트·200턴 평가·힌트 없음)은 유지하며 새 Slurm 스크립트에서 후속 실험 설정을 명시한다.

## 제한적 힌트

50턴 연속 최초 도구 획득·새 퍼즐 전이·유효 조합이 없으면 다음 행동부터 힌트를 최대10턴 노출한다. 그 전에 진전이 생기면 즉시 지운다. 계속 진전이 없으면100·150…턴 지점에서 다시 최대10턴 노출한다. 에피소드 리셋 시 힌트·완료 추적·이력·보상 중복 방지 상태도 초기화한다. 에피소드가 진행될수록 도움 빈도를 줄이는 별도 스케줄은 이번 파일럿에 넣지 않았다.

공식 `data/reference/key_log_1-1.txt`에서 아직 성공하지 않은 첫 참조 행동을 찾아 **장소와 대상만** 알려준다. 입력 암호·정확한 실행 명령·apply의 도구 이름·craft 조합 쌍은 전달하지 않는다. craft 힌트는 가방의 미완성 도구 설명을 재검토하라는 일반적 문구다. 예: “telephone cabinet close-up으로 돌아가 drawer의 현재 설명과 최근 피드백을 확인하라.” 이 힌트는 정답 경로를 참고한 외부 도움이며 모델이 스스로 발견한 단서로 취급하지 않는다.

환경 이동이나 정답 행동을 강제로 실행하지 않는다. 원 논문의 강한 정답 힌트·자동 이동/행동 대체 방식의 재현이 아니다. 명령은 매 턴 모델이 생성하며 힌트를 본 응답도 PPO 표본에 포함한다. 학습 프롬프트의 조건부 정책과 reference는 동일한 힌트 입력을 사용한다.

`hint` 이벤트에 실제 제공 문구·참조 번호를 남기고 step에는 `hint`, `episode_id`, `episode_received_hint`를 기록한다. 에피소드 요약에는 힌트 노출 턴과 횟수, 사용 이력을 남겨 도움을 받은 탈출과 무힌트 탈출을 구분한다. 평가는 힌트 객체를 만들지 않고, 평가 수집기에 힌트가 들어오면 예외를 내도록 했다. 과거 에피소드의 이력이나 힌트도 평가로 옮기지 않는다.

## 에피소드 경계와 GAE

실제 탈출은 terminal로 처리해 미래 가치0, 다음 에피소드로의 GAE 연결0이다. 512턴 제한은 truncation으로 구분해 리셋 전 다음 관찰의 가치 V를 당시 수집 정책으로 계산한다. 마지막 생성 토큰의 학습용 보상에 gamma×V를 더하고 GAE 연결을 끊는다. 다음 게임의 초기 가치·보상이 이전 게임으로 전파되지 않도록 한다. 원래 환경 보상과 terminal/truncated/timeout_value는 rollout에 구분해 보존한다. 일반32턴 rollout 경계에서는 기존대로 다음 관찰 가치를 bootstrap한다.

## 실행 명령

CPU 검증 후 새 경계·힌트 경로의 GPU smoke:

```bash
cd /home/jaehyun/RL_Project
PYTHONPATH=src:tests qwen35_env/.venv/bin/python -m unittest -v \
  test_escape_qwen35 test_escape_ppo_qwen35 test_escape_training_hints && \
sbatch --qos=dev --time=00:20:00 scripts/run_escape_ppo_qwen35_hints.sh --smoke
```

새 CPU 검증10개를 포함해 전체32개를 준비했다. 힌트 임계점·노출 만료·진전 후 초기화, 정답 비노출, 도구 소모 후 완료 추적, 평가 분리, timeout bootstrap 및 에피소드 간 보상 차단, 기존 수학 회귀, 수집 도중 리셋을 확인한다. 실제4B 가중치·GPU는 CPU 테스트에서 사용하지 않는다. 테스트 실행 결과는 아직 없다.

힌트 smoke는1업데이트×8턴,에피소드4턴,무진전1턴/힌트노출1턴,출력64/문맥2048이며 전후 평가는 각각2턴×1seed다. 이는 짧은 시간에 힌트와 실제 리셋·bootstrap을 통과시키기 위한 검증 설정이다. 최소2에피소드와 실제 힌트 노출, 시간 제한 종료를 확인하지 못하면 실패 종료한다. 본 성능 평가가 아니다.

smoke가 정상 완료된 뒤 본 파일럿:

```bash
cd /home/jaehyun/RL_Project
sbatch scripts/run_escape_ppo_qwen35_hints.sh
```

기본 a5000 GPU1/CPU2/RAM48GB,normal QoS/최대4시간이다. 이번 읽기 전용 Slurm 조회에서 계정의 normal 사용 가능과 a5000 AllowQos=ALL을 확인했다. dev는2시간 상한이라 늘어난 학습에는 normal을 선택했다. 4시간은 완료 보장이 아니라 상한이며 실제 시간은 행동·입력 길이에 따라 달라진다. 원본 실험24분45초를 단순8배로 잡는 것도 평가 비중이 달라 정확하지 않다.

## 기록과 한계

NAS 결과: `/mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_hints/RUN_ID/`. 콘솔: `/mnt/nas/jaehyun/RL_Project/logs/llm/ppo_qwen35_hints_JOBID.out` 및 `.err`. 매 업데이트 어댑터·value head·optimizer/RNG·rollout, 코드/참조 경로/환경 lock의 해시, 에피소드별 진전·힌트 이력과 무힌트 전후 평가를 보존한다. PPO 계산 시작 때도 콘솔에 update 번호와 누적 수집 턴을 출력한다.

최초 실행 당시에는 재개 CLI가 없었다. 아래 후속 구현은 에피소드 종료 경계에서의 재개만 지원한다. GPU 제출·중단·재제출·패키지 설치는 모두 사용자 담당이며 어시스턴트는 수행하지 않는다. 왕복/패턴 감점과 매 턴 감점은 추가하지 않았다.

## 체크포인트 재개 (2026-11-23 15:39 KST 준비)

완료 확인(2026-11-23 23:56 KST): 본 재개 job308은16:20:09~18:31:06,2:10:57에정상 종료했다. NAS `20261123_162036_779e415d`에누적4096턴/128업데이트와checkpoint_128을 저장했다. 추가64업데이트/optimizer765회,오류 이벤트 없음이다. 무힌트 주요 단계는seed101 2→1,seed202 7→1로 악화했고 사후 두 평가 모두512턴 중508턴이 이동,탈출0/2다. 실행 성공과 성능 개선을 구분한다.

job279의 `checkpoint_064`에서 추가64업데이트×32턴=2048턴을 학습한다. 누적4096턴/128업데이트이며 보상·힌트·생성·PPO 설정을 유지한다. 추가 전후 무힌트 평가는 각각512턴×2seeds이며 before는2048턴 학습 정책, after는4096턴 학습 정책이다. 이번 실행의 추가 평가2048턴은 학습량에 포함하지 않는다.

`--resume`은 LoRA·value head·AdamW 모멘트·Python/Torch/CUDA 난수를 복원한다. 모델 로딩과 사전 평가 후 학습 난수를 복원하고 새 에피소드를 시작한다. KL reference는 계속 어댑터를 비활성화한 원본 모델이다. 같은 GPU에서도 수치적 비결정성 때문에 모든 trajectory의 비트 단위 재현을 보장하지 않는다.

기존 저장 파일에는 게임 상태가 없으므로 에피소드 중간 체크포인트는 거부한다. 마지막 rollout이 실제 탈출 또는 episode_turns 제한으로 끝난 경우만 재개한다. job279의 마지막 로그는 episode3/turn511로 경계에 해당한다. 부모 manifest, 대응 rollout_NNN.pt, adapter 및 training_state.pt가 함께 있어야 한다. 설정·revision·보상·프롬프트·환경/핵심 소스 해시 불일치도 거부한다. 부모 NAS는 읽기만 하고 자식 run의 manifest에 부모 경로와 체크포인트 파일 해시를 남긴다. 새 저장은 pending 디렉터리가 완성된 뒤 이름을 바꾼다.

CPU 테스트와 실제 checkpoint_064 복원 GPU smoke를 먼저 실행한다. 준비된 전체 테스트는40개(기존32+재개8)이며 어시스턴트가 실행하지 않았다.

```bash
cd /home/jaehyun/RL_Project
PPO_RESUME_CHECKPOINT=/mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_hints/20261123_035159_75372999/checkpoint_064
PYTHONPATH=src:tests qwen35_env/.venv/bin/python -m unittest -v \
  test_escape_qwen35 test_escape_ppo_qwen35 test_escape_training_hints test_escape_ppo_resume && \
sbatch --qos=dev --time=00:20:00 scripts/run_escape_ppo_qwen35_hints.sh \
  --resume "$PPO_RESUME_CHECKPOINT" --resume_smoke
```

`--resume_smoke`는 추가1업데이트/32턴과 전후 각2턴(seed101)만 수행한다. 학습용512턴 제한·힌트50/10·출력256·문맥4096은 그대로다. 최초 힌트 검증용 `--smoke`와 섞으면 거부한다. 완료 기준은 Slurm COMPLETED/0:0, resume_loaded 및 resume_rng_restored 이벤트, 새로운 checkpoint_065, 실제 optimizer 갱신과 양수 adapter_delta_l2다. 요약 initial_train_turns2048/additional_train_turns32/completed_train_turns2080이어야 한다. 32턴 검증은 새 에피소드의50턴 힌트 발동까지 검증하지 않는다. smoke 결과는 본 학습의 부모로 허용하지 않는다.

smoke 성공을 확인한 뒤 **같은 원래 checkpoint_064**에서 본 재개를 실행한다. 아래 명령은 단독으로도 실행할 수 있다.

```bash
cd /home/jaehyun/RL_Project
sbatch scripts/run_escape_ppo_qwen35_hints.sh --updates 64 \
  --resume /mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_hints/20261123_035159_75372999/checkpoint_064
```

자원은 A5000 GPU1/CPU2/RAM48GB/normal/최대4시간이다. NAS `logs/ppo_qwen35_hints/새RUN_ID/`의 checkpoint_128과 summary에서 initial_train_turns2048/additional_train_turns2048/completed_train_turns4096을 확인한다. 콘솔/events의 update는0부터 세므로64~127, 체크포인트는65~128이다. 에피소드 ID는4부터 이어간다. summary의 updates/training_episodes는 이번 실행분만 담고 누적 수치와 부모 링크는 별도 필드에 기록한다. 중간 종료 시에도 경계 체크포인트까지만 재개할 수 있고 그 이후 진행은 다시 수집해야 한다.
