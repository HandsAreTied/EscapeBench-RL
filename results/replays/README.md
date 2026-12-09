# 평가 Trajectory 재생 자료

Baseline, PPO, SFT, SFT+GAIL-PPO 각각 세 환경과 네 시드의 전체 평가 기록을 포함한다. 성공 여부와 관계없이 48개 시행을 모두 제공한다.

- `*.jsonl.gz`: 턴별 공개 관찰, 실행된 Action, Plan, 힌트, 환경 반응과 결과.
- `manifest.json`: 방법, 환경, 시드, 행동 수, 최종 탈출 여부와 파일 해시.
- `verification.json`: 모델 없는 CPU 환경의 전체 재생 검증 결과.

[실행 방법](../../docs/REPRODUCING.md#trajectory-재생)

재생에는 PyYAML과 고정된 EscapeBench 환경 코드가 필요하다. 원본 평가 로그의 환경 관찰 및 실행된 Action을 사용하며 모델을 다시 호출하지 않는다. 메모 응답과 형식 오류 안내는 저장된 내용을 표시한다.

실험 서버의 원본 `events.jsonl`에서 자료를 다시 추출하려면 저장소 루트에서 다음을 실행한다.

```bash
python3 scripts/export_replays.py \
  --source baseline=/PATH/TO/BASELINE/events.jsonl \
  --source ppo=/PATH/TO/PPO/events.jsonl \
  --source sft=/PATH/TO/SFT/events.jsonl \
  --source gail=/PATH/TO/GAIL/events.jsonl
```

각 입력은 처음부터 완료한 세 환경과 네 시드의 평가 로그여야 한다. 재개 과정에서 나뉜 로그나 학습 중 Episode 초기화가 포함된 로그는 이 추출기의 입력 형식에 해당하지 않는다.
