# Qwen3.5 힌트 평가·순환 이동 보상 비교

> 2026-11-25 파일 정리: 아래 실행 명령은 프로젝트 루트 기준이다. Python은 `src/`, 테스트는 `tests/`, Slurm은 `scripts/`에 있다. 과거 실험 설정·결과는 당시 기록이다.

2026-11-24 01:35 KST 구현 완료. 사용자는 CPU 테스트와 짧은 GPU 검증을 어시스턴트에게 허용했다. 본 실험 제출은 사용자 담당이다.

검증 현황: CPU52개가3.531초에통과(exit0)했다. NAS `logs/validation/reward_compare_cpu_20261124.log`에 저장했다. bash -n도 통과했고EscapeBench원본은변경하지 않았다. GPU smoke323은01:34:43제출했으나01:35현재PENDING(Resources)이며실행검증은미완료다. A5000 GPU2개가모두할당 중이다. 본 실험 두 조건은제출하지 않았다.

최신 검증(01:53 KST): 사용자가 A6000전환을요청해job323을dev파티션(hailolab-a6000,RTX PRO6000 Blackwell Max-Q)에배치했고01:52:08~01:52:40,32초에COMPLETED/0:0을확인했다. NAS run `20261124_015212_95aa8a8c`에서정책초기화/빈optimizer/0value,학습8턴·optimizer7회·adapter변화0.04471823·checkpoint_001,훈련힌트3턴/전후평가힌트5·4턴을검증했다. 오류이벤트없고peak allocated8.555GiB/reserved8.813GiB다. KL조기중단은정상제어로처리됐고전체작업은완료했다. loop감점발동은이번GPU궤적에서0회이며발동/면제는CPU테스트로검증했다. 본실험은미제출이다. 위대기기록은이전관찰이다.

## 비교 조건

본실험완료(2026-11-24 12:06 KST 확인): NAS묶음 `compare_20261124_021432_2zswkQ`,job326/327/328/329모두COMPLETED/0:0,전체02:14:33~05:09:49(2:55:16)이다. 각조건2048학습턴/64업데이트및최종checkpoint_064가저장됐고두2부재개도성공했다. 오류이벤트0개다. 최초공통힌트평가주요단계13/8→최종기존13/14·감점15/15(각24개중),실제탈출은모두0/2다. 최종이동합계584/667,loop탐지225/237이므로반복감점이기존보상보다순환을더줄였다는결론은없다. 중간감점정책의17/24결과는별도로구분한다. 실행완료와학습성과를분리해서해석한다.

최신 실행 방식(2026-11-24 02:13 KST): 사용자요청으로일반a6000대기324/325를취소했고아래dev분할명령을준비했다. 아래기존4시간단일작업명령은과거안내이며중복제출하지않는다.

```bash
cd /home/jaehyun/RL_Project
bash scripts/submit_escape_ppo_reward_dev.sh
```

이한번의명령은 base1→base2→loop1→loop2 네작업을afterok로연결한다. 동시실행은GPU1개이며각작업dev/QoS dev/CPU2/RAM48G/2시간상한이다. 작업당1024학습턴,조건당총2048학습턴이다. 학습량·힌트50/10·평가512턴×2seeds·보상조건은유지하고각구간마다전후평가하므로추가중간평가가생긴다. 각조건의최초before와2부after를주비교로사용한다. 2시간은완료보장이아니며시간초과/실패시후속작업은시작하지않는다.

NAS `logs/ppo_qwen35_reward_dev/compare_날짜_고유문자/` 아래jobs.tsv에4개jobID를기록하고base_part1/base_part2/loop_part1/loop_part2에각run을보존한다. 1부최종checkpoint_032를2부가복원하고최종checkpoint_064가조건별2048턴정책이다. 최초정책출처의checkpoint_064(과거job279)와새조건의최종checkpoint_064를전체경로로구분한다. 어댑터만초기화하는것은1부뿐이며2부에서는가치함수·optimizer·난수도복원한다.

1부마지막게임이512턴제한/탈출에해당하지않으면 --segment_reset_end가그지점을명시적시간제한으로처리한다. 리셋전V를bootstrap하고GAE를끊어2부새게임의보상이넘어오지않는다. 정상512턴경계와실제탈출처리는그대로다. 상태를몰래버리거나이전게임이이어지는것처럼기록하지않는다.

새CPU분할검증5개포함총57개가3.824초에통과했다. 로그는NAS `logs/validation/reward_dev_cpu_20261124.log`다. 가짜sbatch/scancel로의존성·제출실패정리를검증했으며이테스트에서실제본작업을제출하지않았다. 새분할경로의GPU검증은아직없다. 앞선323GPU성공은정책초기화·힌트평가·PPO공통경로에대한것이다.

두 조건 모두 job279 checkpoint_064의 LoRA 정책만 가져온다. 가치 함수는0,AdamW 모멘트는빈 상태,seed42,에피소드/업데이트 카운터0으로 새로 시작한다. 부모 정책의2048턴은 manifest policy_origin에 기록하며 새 실험의학습2048턴과 구분한다. reference는 원본 Qwen3.5-4B다. --resume과 --init_policy는 함께 사용할 수 없다.

학습/전후 평가 모두50턴 무진전 시 장소·대상 힌트를 최대10턴 제공한다. 정답 명령·암호·강제 행동은 없다. 각 평가 seed마다 게임·힌트·보상 추적 상태를 초기화한다. 기존 무힌트 평가 기본값은 유지하고 새 스크립트에서 --eval_hints를 지정한다.

조건A는 loop_penalty0,조건B는−0.02다. 둘 다 loop_tracking을 켜 같은 탐지 지표를 수집한다. 나머지는 같은 설정이다: 추가64×32=2048학습턴,에피소드512턴,전후 각각seed101/202×512턴. 기존 최초 도구+0.1/진전+0.2/탈출+10/오류−0.05를 유지한다. 새 장소 탐색과 일반 이동은0이며 힌트 수신/명령 일치 자체에는 보상이 없다.

## 순환 이동 판정

현재 위치를 제외한 게임의 장면 가시성,아이템/도구의현재상태·가시성·상호작용 가능 여부·현재 상태 조건,가방 상태를 SHA256으로 비교한다. 부분 적용으로 wait_for가 줄어드는 경우도 상태 변화다. 내부 보상 판정용이며 숨겨진 정답을 프롬프트에 추가하지 않는다. 로그에는 상태 해시만 남긴다.

최근12턴의 도착 기록에서 같은 장소에세 번째 이상 도착한 성공 move에만 감점한다. 매 행동마다 시간 창을 갱신하되 무효 행동은 방문 횟수에 넣지 않는다. 실제 상태 변화·최초 진전·새 장소 탐색이면 기록을 초기화한다. 새 도구를 얻은 뒤 예전 방으로 돌아가는 정상 이동은 감점하지 않는다. 초기화 시 현재 위치를 첫 도착으로 기록한다. 이 규칙은 정체의 일부 패턴을 다루는 실험적 휴리스틱이며 모든 불필요한 행동이나 긴 순환을 제거한다고 보장하지 않는다.

## 검증과 실행

CPU 검증은 기존 회귀와 새 보상/평가/정책 초기화 테스트를 함께 수행한다. 새 GPU smoke는8학습턴/1업데이트/에피소드4턴,힌트1턴 무진전/1턴 노출,전후 각8턴/seed101로 구성한다. 정책 초기화·PPO 갱신·에피소드 경계·학습 및 평가 힌트 노출을 확인한다. 반복 감점의 발동/면제는 결정적 CPU 게임 전이 테스트로 검증하며 짧은 GPU 모델 행동이 반드시 반복을 선택한다고 가정하지 않는다.

```bash
cd /home/jaehyun/RL_Project
PYTHONPATH=src:tests qwen35_env/.venv/bin/python -m unittest -v test_escape_qwen35 test_escape_ppo_qwen35 test_escape_training_hints test_escape_ppo_resume test_escape_loop_reward
sbatch --qos=dev --time=00:20:00 scripts/run_escape_ppo_qwen35_reward.sh --smoke
```

GPU는A5000 1장,CPU2,RAM48G이다. NAS는 `/mnt/nas/jaehyun/RL_Project/logs/ppo_qwen35_reward/RUN_ID/`,콘솔은 `logs/llm/ppo_qwen35_reward_JOBID.out/.err`다. 부모 체크포인트는 수정하지 않는다. 새 run에는 소스·설정·부모 가중치 해시·정책 초기화 이벤트·힌트·loop_count/보상성분·checkpoint를 기록한다.

본 실험은 검증 후 사용자가 아래 두 명령을 제출한다. 어시스턴트는 본 실험을 실행하지 않는다.

```bash
cd /home/jaehyun/RL_Project
sbatch --partition=a6000 --qos=normal --time=04:00:00 --job-name=ppo_reward_base \
  scripts/run_escape_ppo_qwen35_reward.sh --loop_penalty 0
sbatch --partition=a6000 --qos=normal --time=04:00:00 --job-name=ppo_reward_loop \
  scripts/run_escape_ppo_qwen35_reward.sh --loop_penalty -0.02
```

사용자에게 안내한 본 실험은 A6000 일반 파티션/normal QoS/4시간 상한이다. 스크립트 기본 A5000을 명령행에서 덮어쓴다. GPU smoke를 돌린 dev 파티션은2시간 상한이라 본 실험의4시간 요청을 받을 수 없다. a6000 일반 파티션은그룹7GPU 한도가 있으므로 미할당GPU1개가 보여도 자원/QoS 대기가 발생할 수 있다. 두 작업은독립적으로 같은checkpoint_064에서 시작하며 각각학습2048턴·전후평가2048턴을 수행한다. 두 실험 전체학습량은4096턴이다.

평가는 힌트 사용 탈출률,24개 주요 단계,16개 도구,이동 비중,순환 탐지 횟수,힌트 수/노출 턴을 함께 본다. 서로 다른 보상 함수의 총보상을 직접 성능 순위로 사용하지 않는다. 같은 게임의seed2개이므로 일반화 결론을 내리지 않는다. 과거 무힌트 평가와 새로운 힌트 평가의 차이를 보상 변경 단독 효과로 해석하지 않는다.
