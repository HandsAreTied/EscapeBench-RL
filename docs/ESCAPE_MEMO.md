# 원래 프롬프트와 선택 조회 메모 비교

> 2026-11-25 파일 정리: 아래 실행 명령은 프로젝트 루트 기준이다. Python은 `src/`, 테스트는 `tests/`, Slurm은 `scripts/`에 있다. 과거 실험 설정·결과는 당시 기록이다.

## 원본 모델 비교 추가 (2026-11-24 18:48 KST)

LoRA 메모 실험job555는16분33초에정상완료했고2048턴·주요조건22/24·도구16/16·탈출실패·memo212회였다. 동일조건에서어댑터를연결하지않은원본Qwen3.5-4B를비교한다. --base_model은LoRA생성과가중치복원을모두건너뛰며기존checkpoint는설정비교출처로만사용한다. 실제정책출처와비교출처는manifest에서분리한다. CPU15개/1.784초통과,로그NAS `logs/validation/base_memo_cpu_20261124.log`. 실제원본4B GPU추론은미실행이다.

```bash
cd /home/jaehyun/RL_Project
sbatch --job-name=qwen35_base_memo scripts/run_escape_qwen35_goal.sh --allow_prompt_change --memo --base_model
```

같은dev/1GPU/2CPU/48G/2시간상한,seed202/2048턴/힌트50·10/최근10이력/4096문맥/256출력/temperature0.7/동결추론이다. 콘솔은기존qwen35_escape_goal_JOBID.out,결과는NAS logs/qwen35_escape_goal/RUN_ID에저장한다. policy_ready의adapter_loaded=false/lora_parameter_count=0/trainable_parameters=0을확인한다.

사용자 선택: job362의 원래 자체 프롬프트에 `memo(): Read automatically recorded observations from earlier turns.` 한 줄만 추가한다. 예시와 원문 추가 지침은 제외한다. 기존 정책을 동결하고 추가 PPO 학습 없이 비교한다.

2026-11-24 18:24 KST 검증: CPU56개가4.718초에통과했다. 로그는NAS `logs/validation/memo_cpu_20261124.log`다. job362전체관찰재생의최종메모36기록/2페이지중첫페이지1067토큰에문자와숫자대응표가함께남고,미발견출구암호는들어가지않았다. 금고관찰과조회본문의CPU입력구성은1528토큰/추가이력삭제0이다. GPU검증·본실행은아직하지않았다.

- 자동 기록: 모델에게 제공된 현재 관찰의 장면 설명과 가방 도구 설명만 저장한다. 장소/도구별 마지막으로 관찰한 설명과 변경 관찰 턴을 보존하며 중복은 합친다. 다시 관찰하기 전에는 과거 기록으로 남는다. 도구 기록은 과거 관찰이며 현재 소지 목록이 아니다.
- 메모는 게임 객체나 숨겨진 상태/정답/참조 파일을 읽지 않는다. 힌트·행동 번호를 저장하지 않고 암호 계산이나 단서의 중요도 판정도 하지 않는다. 보상 트래커의 내부 상태 감사와 메모의 입력 경로는 구분한다.
- `Action: memo()`는 환경 명령을 실행하지 않고 기록을 반환한다. 전체 턴 1회를 쓰고 조회 보상은0이다. 무진전/힌트 타이머와 반복 이동의12턴 창에도 한 턴으로 반영한다. 힌트를 초기화하는 진전으로 처리하지 않는다.
- 조회 결과는 행동 피드백으로 다음 입력에 전달되며 기존 최근10턴 이력 정책을 따른다. 평소에 메모 전체를 자동 주입하지 않는다. 현재 장면은 항상 함께 제공한다.
- 전체 기록은 유지한다. 긴 메모는 최대1200토큰 페이지로 나누고 최근 변경 관찰부터 보여준다. 추가 `memo()`마다 다음 페이지를 반환하며 한 바퀴 뒤 처음으로 돌아간다. 새 기록/내용 갱신 시 첫 페이지로 돌아간다. 기록 수·페이지 수/번호·조회 수를 로그에 남긴다. 이력 길이/4096토큰 한도에 의해 이전 조회 결과가 빠질 수 있으며 dropped_history_turns와 전체 입력으로 감사할 수 있다.
- 기본 행동·보상·게임과 힌트50/10,checkpoint_032,seed202,temperature0.7,출력256,문맥4096,총2048턴을 유지한다. 총턴=게임행동시도+메모조회이며 실패 명령도 게임행동시도에 포함된다. 성공 판정은 기존 실제 출구 상태다.

```bash
cd /home/jaehyun/RL_Project
sbatch --job-name=qwen35_memo scripts/run_escape_qwen35_goal.sh --allow_prompt_change --memo
```

dev/1GPU/2CPU/48G/2시간상한이다. 본 실험 제출은 사용자 담당이다. NAS `logs/qwen35_escape_goal/RUN_ID`에 실제 메모 지시문·기본 지시문·설정·소스·정책 해시·전체 입력/행동/조회 결과·최종 요약을 저장한다. 콘솔은 `logs/llm/qwen35_escape_goal_JOBID.out`이다. 원본 EscapeBench와 학습 체크포인트는 수정하지 않는다.

핵심 지표는 실제 탈출, 주요조건/도구, 총턴/조회턴, 대상오류/무효과/이동반복, 조회 후 단서에 맞는 행동 여부다. 한 seed의 조건 비교이며 성공 여부만으로 일반적인 효과를 확정하지 않는다. 기존 job362는22/24·16/16·탈출실패,원문지침+예시490은13/24,기존지침+예시535는18/24다.
