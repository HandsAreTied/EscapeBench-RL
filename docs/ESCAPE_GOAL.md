# 실제 탈출 우선 시도

> 2026-11-25 파일 정리: 아래 실행 명령은 프로젝트 루트 기준이다. Python은 `src/`, 테스트는 `tests/`, Slurm은 `scripts/`에 있다. 과거 실험 설정·결과는 당시 기록이다.

2026-11-24: 사용자는 우선 실제 탈출시키는 것을 목표로 하자고 요청했다. 보상 비교 결과를 보존하고 성공 경험 확보를 다음 우선순위로 둔다. 본 GPU 실행은 사용자 담당이다.

12:34 KST 검증: 새CPU4개가0.110초에통과했고Slurm스크립트bash -n도통과했다. 로그는NAS `logs/validation/escape_goal_cpu_20261124.log`다. 선택한adapter존재와EscapeBench원본보존을확인했다. 이새실행기의GPU실행은아직하지않았다.

최신검증(12:48 KST): 사용자요청으로CPU전체61개를실행해4.329초에통과했고GPU smoke359는12:47:16~12:47:28,12초에COMPLETED/0:0이다. NAS `logs/qwen35_escape_goal/20261124_124720_02767b2d`에정책복원·가중치동결(trainable0)·8턴추론·힌트6턴·오류없음·training_updates0을확인했다. summary turn_limit/actual_escape false는8턴제한의동작검증결과다. smoke힌트는1/1이고본시도는50/10이다. GPUpeak allocated8.283GiB,반납완료. CPU로그 `logs/validation/escape_goal_preflight_20261124.log`. 본2048턴실행은미제출이다. 위GPU미실행문구는이전기록이다.

## 근거와 첫 시도

최고 단일 진척은 감점조건1부 checkpoint_032의after seed202에서주요단계17/24·도구15/16이었다. 원본로그 `logs/ppo_qwen35_reward_dev/compare_20261124_021432_2zswkQ/loop_part1/20261124_033832_cf194a16/events.jsonl`에서turn403거울완성,463도구함개방,464드라이버·466퓨즈수집,478환풍기개방,490사물함열쇠수집을확인했다. 이후21턴은이동/대상오류였고512턴상한으로끝났다. 탈출할능력이없다고확정하기보다이정책의한게임실행을늘리는것을우선한다.

같은중간정책·seed202로새게임부터시작해최대2048턴까지한에피소드를유지한다. 저장된512턴환경을복원하는것은아니다. 기존생성조건(memory10/context4096/max_new256/temperature0.7)과장소·대상힌트50/10을유지한다. GPU수치비결정성때문에처음512턴이동일하게재현된다고보장하지않는다. 실제출구상태로성공을판정하며성공즉시종료한다. 정답명령/암호주입·강제이동·자동정답행동은추가하지않는다.

이실행은optimizer없이가중치를동결한탈출시도다. 보상/loop지표는기록하지만온라인업데이트는없다. 따라서탈출에성공해도추가강화학습의성과라고표현하지않는다. 이전평가를보고고른정책/seed라독립성능평가나일반화근거로사용하지않는다.

## 명령과 기록

2026-11-24 18:48 KST: 원본모델+메모비교는 `sbatch --job-name=qwen35_base_memo scripts/run_escape_qwen35_goal.sh --allow_prompt_change --memo --base_model`로사용자가제출한다. --base_model에서LoRA생성·복원을하지않으며checkpoint는비교조건참조용이다. 상세설계·CPU검증은ESCAPE_MEMO.md에기록했다.

2026-11-24 18:24 KST 현재 기본 프롬프트는job362원문으로복원됐다. 사용자선택인메모조건은다음명령으로실행한다. 메모지시문은이모드에서만추가되며세부와CPU검증은ESCAPE_MEMO.md를참조한다. 아래예시조건명령은과거시점기록이다.

```bash
cd /home/jaehyun/RL_Project
sbatch --job-name=qwen35_memo scripts/run_escape_qwen35_goal.sh --allow_prompt_change --memo
```

2026-11-24 17:47 KST 현재 활성 조건은 **job362 기존 자체 지시문 + job490의 독립 명령 예시5개**다. 예시를 제외한 원문이362와정확히동일함을검증했다. 예시+원본지침조건의실행490은NAS `logs/qwen35_escape_goal/20261124_170548_5af310bb`에보존된다. 다음 비교는아래명령으로사용자가제출하며콘솔파일이름은기존qwen35_escape_goal_JOBID.out을유지한다.

```bash
cd /home/jaehyun/RL_Project
sbatch --job-name=qwen35_examples scripts/run_escape_qwen35_goal.sh --allow_prompt_change
```

2026-11-24 16:59 KST: 원본 지침·예시를 반영한 새 프롬프트로 기존 checkpoint_032를 비교할 때는 아래 옵션이 필요하다. 동결 추론 전용 옵션이며 부모/현재 실행기 소스 해시와 지시문 상수를 대조하고, 지시문 상수 외 AST가 같을 때만 허용한다. 모델·revision·게임·원본 환경·DeepSeek 공통 실행기 검증과 학습 재개 검사는 그대로 유지한다. 부모/현재 지시문과 소스 해시를 manifest.policy_origin.prompt_comparison에 기록한다. 기존 무옵션 명령은 새 프롬프트와 과거 체크포인트의 불일치를 거부한다.

```bash
cd /home/jaehyun/RL_Project
sbatch scripts/run_escape_qwen35_goal.sh --allow_prompt_change
```

같은 dev GPU 종류·checkpoint·seed202·최대2048턴·힌트50/10·동결 정책으로 실행한다. 실제 부모 파일의 프롬프트 변경 허용/기본 거부/프롬프트 외 변경 거부 CPU 검증1개가0.374초에 통과했고 bash -n도 통과했다. 이번 변경 후 GPU 검증·본 제출은 하지 않았다. 아래 무옵션 명령은 이전 프롬프트가 같았던 시점의 기록이다.

```bash
cd /home/jaehyun/RL_Project
sbatch scripts/run_escape_qwen35_goal.sh
```

A6000의dev파티션,GPU1/CPU2/RAM48G/2시간상한이다. 실제학습보다추론만수행하므로업데이트시간이없지만실제종료시간은보장하지않는다. NAS `logs/qwen35_escape_goal/RUN_ID/`에manifest/전체입력행동/events/summary/소스와정책해시를저장한다. 콘솔은 `logs/llm/qwen35_escape_goal_JOBID.out/.err`다. summary.reason은실제성공escaped,턴제한turn_limit,중단interrupted,오류error로구분한다. Slurm완료코드0만으로탈출성공이라고판정하지않는다.

이번단계의CPU검증은기존생성조건유지,512턴을넘어도같은게임유지,실제탈출즉시정지,Slurm가드를다룬다. 실패하면마지막진전·힌트대상·남은단서를감사한뒤힌트의빈도/지속성/강도를조정한다. 새수치나정답힌트제공은아직정하지않았다. 성공궤적을학습에활용하는후속방법은별도설계한다.
