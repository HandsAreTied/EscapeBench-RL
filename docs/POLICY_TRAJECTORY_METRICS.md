# 네 학습 방법의 평가 결과

Baseline, PPO, SFT, SFT+GAIL-PPO를 같은 조건으로 평가했다. 세 환경과 네 시드의 총 48개 Trajectory, 89,109행동이다. Train은 1-1과 2-1이며 Test는 3-2다.

## 최종 진행도

Key Steps와 Tools Collected는 종료 시 평균/전체 수다. Tools Collected는 누적 수집 수이며 발견한 수나 현재 가방의 개수가 아니다. Progress는 `(Key Steps + Tools Collected) / (전체 Key Steps + 전체 Tools) × 100`이고 평균 ± 표본 표준편차를 표시한다.

| 환경 | 방법 | 탈출 | Key Steps | Tools Collected | Progress (%) |
|---|---|---:|---:|---:|---:|
| 1-1 | Baseline | 2/4 | 23.00/24 | 16.00/16 | 97.50 ± 2.89 |
| 1-1 | PPO | 1/4 | 20.75/24 | 15.00/16 | 89.38 ± 14.77 |
| 1-1 | SFT | 0/4 | 19.50/24 | 14.75/16 | 85.62 ± 12.97 |
| 1-1 | SFT+GAIL-PPO | 0/4 | 19.50/24 | 15.50/16 | 87.50 ± 6.12 |
| 2-1 | Baseline | 3/4 | 21.00/22 | 22.00/23 | 95.56 ± 7.48 |
| 2-1 | PPO | 2/4 | 20.75/22 | 22.00/23 | 95.00 ± 7.34 |
| 2-1 | SFT | 4/4 | 22.00/22 | 23.00/23 | 100.00 ± 0.00 |
| 2-1 | SFT+GAIL-PPO | 3/4 | 21.00/22 | 21.75/23 | 95.00 ± 7.11 |
| 3-2 | Baseline | 0/4 | 14.25/28 | 12.25/20 | 55.21 ± 9.08 |
| 3-2 | PPO | 0/4 | 11.25/28 | 10.00/20 | 44.27 ± 7.68 |
| 3-2 | SFT | 0/4 | 14.25/28 | 12.25/20 | 55.21 ± 10.42 |
| 3-2 | SFT+GAIL-PPO | 0/4 | 13.00/28 | 11.00/20 | 50.00 ± 12.03 |

## 논문 Metric

[EscapeBench §5.1](https://arxiv.org/html/2412.13549v2#S5.SS1)의 Hints Used, Total Steps, Early Exit Progress를 사용한다. 각 값은 네 시드의 평균이다. Hints Used는 새 힌트 제공 횟수, Total Steps는 실패의 2,048턴까지 포함한 행동 수, Early Exit Progress는 첫 힌트가 보이는 행동 직전의 Progress다. 이 프로젝트의 힌트는 장소와 대상을 안내하므로 논문의 절대 수치와 직접 비교하지 않는다.

| 환경 | 방법 | Hints Used | Total Steps | Early Exit Progress (%) |
|---|---|---:|---:|---:|
| 1-1 | Baseline | 26.50 | 1797.00 | 23.12 |
| 1-1 | PPO | 29.75 | 1908.50 | 15.62 |
| 1-1 | SFT | 35.00 | 2048.00 | 21.25 |
| 1-1 | SFT+GAIL-PPO | 32.75 | 2048.00 | 30.62 |
| 2-1 | Baseline | 23.50 | 1704.50 | 11.11 |
| 2-1 | PPO | 27.50 | 1848.75 | 9.44 |
| 2-1 | SFT | 18.50 | 1304.25 | 14.44 |
| 2-1 | SFT+GAIL-PPO | 19.25 | 1426.25 | 28.33 |
| 3-2 | Baseline | 33.00 | 2048.00 | 4.17 |
| 3-2 | PPO | 35.00 | 2048.00 | 5.21 |
| 3-2 | SFT | 35.00 | 2048.00 | 4.69 |
| 3-2 | SFT+GAIL-PPO | 35.75 | 2048.00 | 6.25 |

## 해석

- 1-1에서 SFT+GAIL-PPO는 SFT보다 도구를 더 수집했다(14.75→15.50). 완료 주요 단계는 19.50으로 같았고 두 방법 모두 탈출하지 못했다.
- 2-1은 SFT가 4/4, SFT+GAIL-PPO가 3/4 탈출했다. 공통 성공 시드의 행동 수는 1601에서 1,351→1,281, 1603에서 1,223→1,562, 1604에서 1,284→814로 변했다. 1602는 SFT만 성공했다.
- Test 3-2에서 SFT+GAIL-PPO의 최종 Progress는 SFT의 55.21%에서 50.00%로 낮아졌다. 네 방법 모두 탈출하지 못했다.
- SFT+GAIL-PPO의 첫 힌트 전 Progress는 세 환경 모두 SFT보다 높았다. 초반 진척의 개선이 최종 과제 완수로 이어지지는 않았다.

## 평균과 시드별 변화

진한 선은 네 시드의 평균, 옅은 선은 개별 시드, 음영은 평균 ±1 표본 표준편차다. 음영은 가능한 범위 안에서 표시하며 신뢰구간이 아니다. 개별 선은 실제 종료에서 끝나고, 평균은 탈출한 시행의 마지막 달성치를 2,048행동까지 유지한다. 실제 기록의 계단형 곡선이며 평활화하지 않았다.

![Progress](../results/policy_metrics/progress_summary.png)

![Tools Collected](../results/policy_metrics/tools_summary.png)

![Key Steps](../results/policy_metrics/key_steps_summary.png)

## 진척 간격

[EscapeBench §5.3](https://arxiv.org/html/2412.13549v2#S5.SS3)의 분석처럼 직전 진척에서 다음 진척까지 필요한 행동 수를 비교한다. 다음 사건이 도구 수집인지 주요 단계 달성인지로 구분한다. 도구를 처음 발견한 뒤 수집하기까지의 지연을 뜻하지 않는다. 종료까지 다음 진척이 없었던 구간은 이 완료 간격 통계에 넣지 않는다.

| 환경 | 방법 | 도구 수집 간격 중앙값 | 주요 단계 간격 중앙값 |
|---|---|---:|---:|
| 1-1 | Baseline | 23 | 7 |
| 1-1 | PPO | 17 | 7 |
| 1-1 | SFT | 4 | 5.5 |
| 1-1 | SFT+GAIL-PPO | 6 | 14.5 |
| 2-1 | Baseline | 16 | 5 |
| 2-1 | PPO | 16 | 7 |
| 2-1 | SFT | 5 | 6 |
| 2-1 | SFT+GAIL-PPO | 4 | 9 |
| 3-2 | Baseline | 25 | 42 |
| 3-2 | PPO | 32 | 19 |
| 3-2 | SFT | 13 | 31 |
| 3-2 | SFT+GAIL-PPO | 5 | 53.5 |

## 평가 시드에 따른 불확실성

동일 시드의 최종 Progress 차이(SFT+GAIL-PPO − SFT)에 대해 95% paired t 근사구간을 계산했다. 자유도는 3이며 차이의 정규성을 가정한다. 네 시드에 대한 탐색적 분석으로, 독립 반복 학습의 변동까지 추정한 결과는 아니다.

| 환경 | 평균 차이 (%p) | 95% CI (%p) |
|---|---:|---:|
| 1-1 | +1.88 | [-26.14, 29.89] |
| 2-1 | -5.00 | [-16.32, 6.32] |
| 3-2 | -5.21 | [-21.78, 11.37] |

[계산에 사용한 시드별 차이와 구간](../reports/data/paired_progress_ci.json). 모든 구간이 0을 포함한다. 평균의 방향은 보고하되 소표본으로 개선 또는 악화를 확정하지 않는다.

## 데이터와 재현

- [시행별 CSV](../results/policy_metrics/episodes.csv)
- [전체 진행 곡선 및 완료 간격 JSON](../results/policy_metrics/metrics.json)
- [평균과 표준편차 JSON](../results/policy_metrics/summary.json)
- [원본 로그 해시와 평가 조건 검증](../results/policy_metrics/validation.json)
- [48개 Trajectory의 환경 재생 검증](../results/replays/verification.json)

```bash
python3 scripts/summarize_results.py
uv run --script scripts/plot_results.py
```

집계는 Python 표준 라이브러리만 사용한다. 그림 생성은 별도 Matplotlib 환경을 사용하며 모델과 GPU는 필요 없다. 같은 이름의 SVG와 PDF도 제공한다. 기존 `progress_game*`, `progress_intervals`, `unfinished_tails` 파일은 이전 세 방법 분석이며 위의 `*_summary` 그림이 네 방법을 포함한 최신 결과다.
