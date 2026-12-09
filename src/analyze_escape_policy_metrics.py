# /// script
# requires-python = ">=3.10"
# dependencies = ["matplotlib==3.10.8", "PyYAML==6.0.3"]
# ///
"""완료된 평가 로그에서 기존 EscapeBench 지표를 재현한다. GPU/모델 import 없음."""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import statistics
from collections import Counter, defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
BASE = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b')
RUNS = {
    'Baseline': BASE / 'batch_scenarios_baseline/20261129_234215_c603cbd0',
    'PPO': BASE / 'ppo_potential_eval/20261204_105943_9c23799d',
    'SFT': BASE / 'expert_sft_eval/20261204_111900_d777c382',
}
COLORS = {'Baseline': '#555555', 'PPO': '#0072B2', 'SFT': '#D55E00'}
FIELDS = ('game', 'seed', 'turn', 'hint', 'adaptive_reasoning', 'key_steps',
          'tools_collected', 'key_steps_delta', 'tools_collected_delta', 'actual_escape',
          'action', 'action_targets', 'action_outcome', 'feedback', 'scene_before',
          'scene_after', 'new_tools')


def require(condition, message):
    if not condition:
        raise ValueError(message)


def dump(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + '\n')


def file_hash(path):
    h = hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b''):
            h.update(chunk)
    return h.hexdigest()


def totals_from_yaml(path):
    """EscapeBench/src/utils.py count_gobal과 동일한 분모. 원본 수정/import 없음."""
    import yaml
    data = yaml.safe_load(path.read_text())
    keys, tools = 0, 0
    for scene in data:
        tools += len(scene.get('tools', []))
        for wrap in scene.get('items', []):
            for state in wrap['item']['states']:
                for transition in state.get('transitions', []):
                    keys += len(transition.get('wait_for', []))
        for wrap in scene.get('tools', []):
            for state in wrap['tool']['states']:
                keys += len(state.get('wait_for', []))
    return keys, tools


def analyze_branch(rows, final, totals, policy):
    """첫 힌트 행동 직전 상태·연속 진척 간격·검열 꼬리를 분리한다."""
    key_total, tool_total = totals
    previous_key = previous_tool = last_progress = 0
    first_hint = early = None
    hints, points, intervals = [], [], []
    outcomes = Counter()
    for n, row in enumerate(rows, 1):
        require(row['turn'] == n - 1, f'{policy}: 누락/중복/순서 오류 turn={row["turn"]}, expected={n-1}')
        require(row['game'] == final['game'] and row['seed'] == final['seed'], '분기 식별 불일치')
        require(not row['actual_escape'] or n == len(rows), '탈출 후 행동이 있음')
        if row['hint'] and first_hint is None:
            first_hint = n
            early = 100 * (previous_key + previous_tool) / (key_total + tool_total)
        if row['adaptive_reasoning']['new_hint_exposure']:
            require(bool(row['hint']), '새 힌트 노출인데 힌트 없음')
            hints.append(n)
        key, tool = row['key_steps'], row['tools_collected']
        dk, dt = key - previous_key, tool - previous_tool
        require(0 <= key <= key_total and 0 <= tool <= tool_total, '진척 범위 오류')
        require(dk >= 0 and dt >= 0, '진척 감소/에피소드 초기화 감지')
        require(dk == row['key_steps_delta'] and dt == row['tools_collected_delta'], 'delta 불일치')
        if dk or dt:
            gap = n - last_progress
            # 한 행동에 두 종류가 함께 증가하면 각 패널에 동일 간격을 한 번씩 기록한다.
            for kind, delta in [('tool', dt), ('key', dk)]:
                if delta:
                    intervals.append({'kind': kind, 'start_action': last_progress,
                                      'end_action': n, 'actions': gap, 'delta': delta})
            points.append({'action': n, 'key_steps': key, 'tools_collected': tool})
            last_progress = n
        previous_key, previous_tool = key, tool
        outcomes[row['action_outcome']] += 1
    require(bool(rows), '빈 궤적')
    require(final['start_turn'] == 0, '중간 시작 로그는 지원하지 않음')
    require(len(rows) == final['turns'] == final['episode']['turns'], 'summary 행동 수 불일치')
    require(previous_key == final['key_steps'] == final['episode']['key_steps'], 'summary 주요단계 불일치')
    require(previous_tool == final['episode']['tools_collected'], 'summary 수집도구 불일치')
    require(key_total == final['total_key_steps'], 'YAML 주요단계 분모 불일치')
    require(rows[-1]['actual_escape'] == final['actual_escape'] == final['episode']['actual_escape'], 'summary 탈출 불일치')
    require(dict(outcomes) == final['episode']['outcomes'], 'summary 행동 분류 불일치')
    require(len(hints) == final['episode']['hint_count'], 'summary 힌트 수 불일치')
    require(final['status'] in ('escaped', 'turn_limit'), '비정상 종료')
    require((final['status'] == 'escaped') == final['actual_escape'], '종료 유형 불일치')
    if not final['actual_escape']:
        require(len(rows) == final['planned_turns'], '턴 상한 전에 종료')
    if early is None:
        early = 100 * (previous_key + previous_tool) / (key_total + tool_total)
    return {
        'policy': policy, 'game': final['game'], 'seed': final['seed'],
        'total_steps': len(rows), 'actual_escape': final['actual_escape'],
        'escape_steps': len(rows) if final['actual_escape'] else None,
        'key_steps': previous_key, 'total_key_steps': key_total,
        'tools_collected': previous_tool, 'total_tools': tool_total,
        'early_exit_progress_pct': early, 'first_hint_action': first_hint,
        'early_exit_endpoint': 'before_first_hint' if first_hint else 'episode_end_without_hint',
        'hints_used': len(hints), 'hint_actions': hints, 'progress_points': points,
        'intervals': intervals, 'outcomes': dict(outcomes),
        'trailing_no_progress_actions': len(rows) - last_progress,
        'tail_censored': not final['actual_escape'],
    }


def read_run(path, policy, totals, expected):
    manifest = json.loads((path / 'manifest.json').read_text())
    for field in ('games', 'seeds', 'turns', 'settings', 'instruction_by_mode', 'model', 'revision'):
        require(manifest[field] == expected[field], f'{policy}: 평가 조건 불일치 {field}')
    summary = json.loads((path / 'summary.json').read_text())
    require(summary['reason'] == 'completed', f'{policy}: 미완료 run')
    groups, counts, digest = defaultdict(list), Counter(), hashlib.sha256()
    with (path / 'events.jsonl').open('rb') as f:
        for line_number, line in enumerate(f, 1):
            digest.update(line)
            event = json.loads(line)
            counts[event['event']] += 1
            if event['event'] == 'step':
                row = {k: event[k] for k in FIELDS}
                row['source_line'] = line_number
                groups[(row['game'], row['seed'])].append(row)
    require(counts['end'] == 1 and counts['error'] == 0, f'{policy}: end/error 이벤트 오류')
    require(counts['step'] == summary['total_environment_turns'], 'run 전체 행동 수 불일치')
    expected_keys = {(g, s) for g in manifest['games'] for s in manifest['seeds']}
    finals = {(r['game'], r['seed']): r for r in summary['evaluations']}
    require(set(groups) == set(finals) == expected_keys, '게임/seed 집합 불일치')
    require(len(finals) == len(summary['evaluations']), '중복 summary 분기')
    results = [analyze_branch(groups[key], finals[key], totals[key[0]], policy) for key in sorted(groups)]
    audit = {'run': str(path), 'event_counts': dict(counts), 'events_sha256': digest.hexdigest(),
             'manifest_sha256': file_hash(path / 'manifest.json'),
             'summary_sha256': file_hash(path / 'summary.json'), 'validation': 'passed'}
    return results, groups, audit


def write_csv(path, rows):
    with path.open('w', newline='') as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def plots(results, output):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.lines import Line2D
    games = sorted({r['game'] for r in results})
    seeds = sorted({r['seed'] for r in results})
    plt.rcParams.update({'font.size': 9, 'pdf.fonttype': 42})
    for game in games:
        fig, axes = plt.subplots(3, len(seeds), figsize=(16, 10), sharex=True, sharey=True)
        for col, seed in enumerate(seeds):
            for r in results:
                if (r['game'], r['seed']) != (game, seed):
                    continue
                points = [{'action': 0, 'key_steps': 0, 'tools_collected': 0}] + r['progress_points']
                if points[-1]['action'] != r['total_steps']:
                    points += [dict(points[-1], action=r['total_steps'])]
                for row, kind in enumerate(('combined', 'key', 'tool')):
                    ax = axes[row, col]
                    def percent(p):
                        if kind == 'combined':
                            return 100 * (p['key_steps'] + p['tools_collected']) / (r['total_key_steps'] + r['total_tools'])
                        field, total = ('key_steps', 'total_key_steps') if kind == 'key' else ('tools_collected', 'total_tools')
                        return 100 * p[field] / r[total]
                    xs, ys = [p['action'] for p in points], [percent(p) for p in points]
                    color = COLORS[r['policy']]
                    ax.step(xs, ys, where='post', color=color, label=r['policy'], alpha=.85)
                    # 힌트는 행동 전 노출이므로 직전 상태에 표시한다.
                    hy = [percent(next(p for p in reversed(points) if p['action'] < t)) for t in r['hint_actions']]
                    ax.scatter(r['hint_actions'], hy, marker='|', s=22, color=color, alpha=.55)
                    ax.scatter([xs[-1]], [ys[-1]], marker='*' if r['actual_escape'] else 'x', color=color, s=55, zorder=5)
                    ax.set_xlim(0, 2048); ax.set_ylim(-3, 103); ax.grid(alpha=.2)
                    if col == 0:
                        ax.set_ylabel({'combined': 'Progress (%)', 'key': 'Key steps (%)', 'tool': 'Tools collected (%)'}[kind])
                    if row == 0:
                        ax.set_title(f'Seed {seed}')
                    if row == 2:
                        ax.set_xlabel('Environment actions (memo included)')
        handles = [Line2D([0], [0], color=c, label=p) for p, c in COLORS.items()]
        handles += [Line2D([0], [0], marker=m, color='black', linestyle='', label=l) for m, l in [('|', 'New hint (pre-action)'), ('*', 'Escape'), ('x', 'Turn limit')]]
        fig.legend(handles=handles, loc='lower center', ncol=6)
        fig.suptitle(f'{game}: individual progress maps; no extension after escape')
        fig.tight_layout(rect=(0, .045, 1, .96))
        for ext in ('png', 'pdf'):
            fig.savefig(output / f'progress_{game}.{ext}', dpi=160)
        plt.close(fig)
    fig, axes = plt.subplots(3, 2, figsize=(12, 11))
    for row, game in enumerate(games):
        for col, kind in enumerate(('tool', 'key')):
            ax = axes[row, col]
            for policy, color in COLORS.items():
                data = sorted(i['actions'] for r in results if r['game'] == game and r['policy'] == policy for i in r['intervals'] if i['kind'] == kind)
                ax.step(data, [(i+1)/len(data) for i in range(len(data))], where='post', color=color, label=f'{policy} (n={len(data)})')
            ax.set_xscale('log'); ax.set_xlim(1, 2048); ax.set_ylim(0, 1.03)
            ax.set_title(f'{game}: next event = {kind}')
            ax.set_xlabel('Actions since previous progress (log scale)')
            ax.set_ylabel('ECDF of completed intervals'); ax.grid(alpha=.2); ax.legend()
    fig.suptitle('Completed progress intervals only; unfinished tails are shown separately\nEvents pooled within each environment; not independent seed samples')
    fig.tight_layout(rect=(0, 0, 1, .94))
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'progress_intervals.{ext}', dpi=160)
    plt.close(fig)
    fig, axes = plt.subplots(3, 1, figsize=(12, 9), sharey=True)
    for ax, game in zip(axes, games):
        for j, (policy, color) in enumerate(COLORS.items()):
            selected = sorted((r for r in results if r['game'] == game and r['policy'] == policy), key=lambda r: r['seed'])
            for x, r in enumerate(selected):
                ax.bar(x + (j-1)*.24, r['trailing_no_progress_actions'], width=.22, color=color, alpha=.8)
                ax.text(x + (j-1)*.24, r['trailing_no_progress_actions'] + 15,
                        f'{r["trailing_no_progress_actions"]}' if r['tail_censored'] else 'escape',
                        ha='center', fontsize=8, rotation=0 if r['tail_censored'] else 90)
        ax.set_xticks(range(len(seeds)), seeds); ax.set_ylim(0, 1400)
        ax.set_title(game); ax.set_ylabel('Unfinished tail (actions)'); ax.grid(axis='y', alpha=.2)
    axes[-1].set_xlabel('Seed')
    fig.legend(handles=[Line2D([0],[0],color=c,lw=6,label=p) for p,c in COLORS.items()], loc='lower center',ncol=3)
    fig.suptitle('No progress after the last completed event until the action limit\nCensored durations: next progress was not observed, not a completed interval')
    fig.tight_layout(rect=(0, .04, 1, .93))
    for ext in ('png', 'pdf'):
        fig.savefig(output / f'unfinished_tails.{ext}', dpi=160)
    plt.close(fig)


def report(results, audit, output):
    lines = ['# Baseline·PPO·SFT 궤적 비교', '',
             '36개 평가 궤적, 총 67,020행동. Train: 1-1·2-1, Test: 3-2. 각 환경·정책당 seed 1601–1604 네 개다.', '',
             '## 지표와 계산 규칙', '',
             '[EscapeBench §5.1·§5.3, Figures 7–8](https://arxiv.org/html/2412.13549v2)에서 사용한 진척 지도, 진척 간격 분포, Early Exit Progress, Hints Used, Total Steps를 사용한다. 새 합성 점수는 만들지 않는다.', '',
             '- 진척은 `(완료 주요단계 + 수집 도구)/(전체 주요단계 + 전체 도구)`다. 그래프에 주요단계·도구 곡선도 각각 표시한다.',
             '- 진척 간격은 직전 **어떤 종류든** 진척이 있었던 행동부터 다음 진척 행동까지다. 첫 간격의 시작은 0이다. 다음 사건이 도구/주요단계인지로 나눈다. 동시에 둘 다 증가하면 두 분류에 같은 간격을 한 번씩 기록한다. delta가 2여도 사건은 한 번이다.',
             '- Early Exit Progress는 첫 힌트가 보이는 행동 **직전** 진척이다. 힌트 없이 끝난 경우 종료 진척을 사용하고 별도 endpoint로 표시한다.',
             '- Hints Used는 새 힌트 제공 횟수다. 힌트가 여러 턴 유지되는 것은 중복 계산하지 않는다.',
             '- 행동 번호는 로그의 0-based turn에 1을 더한다. memo()도 한 행동이다. 성공 후 곡선을 연장하지 않는다.',
             '- 종료 시 다음 진척이 관측되지 않은 구간은 우측 검열 구간으로 따로 표시한다. 완료 간격 평균에 넣거나 0으로 대체하지 않는다. 이 그림은 보조 설명이며 새 성능 점수가 아니다.',
             '- 행동 간격 분포는 네 궤적의 사건을 모은 기술 통계다. 많은 사건을 독립 평가 표본처럼 사용한 유의성 검정은 하지 않는다.',
             '- 우리 힌트는 장소·대상 안내/10턴 유지이며 원 논문의 힌트와 다르다. 논문 절대 수치와 직접 비교하지 않는다. Early Exit Progress도 별도 무힌트 전체 평가를 대신하지 않는다.', '',
             '## 환경별 결과', '',
             '| 환경 | 정책 | 탈출 | 성공 행동 수(seed:수) | Early Exit Progress 평균(%) | Hints Used 평균 | Total Steps 평균(실패 포함) |',
             '| --- | --- | --- | --- | --- | --- | --- |']
    for game in sorted({r['game'] for r in results}):
        for policy in COLORS:
            group = [r for r in results if r['game'] == game and r['policy'] == policy]
            success = ', '.join(f'{r["seed"]}:{r["escape_steps"]}' for r in group if r['actual_escape']) or '—'
            lines.append(f'| {game} | {policy} | {sum(r["actual_escape"] for r in group)}/4 | {success} | {statistics.mean(r["early_exit_progress_pct"] for r in group):.2f} | {statistics.mean(r["hints_used"] for r in group):.2f} | {statistics.mean(r["total_steps"] for r in group):.2f} |')
    lines += ['', 'Total Steps 평균에는 실패의 2048행동도 포함한다. **탈출 소요시간 평균이 아니다.** 성공 속도는 양쪽 모두 성공한 동일 seed에서 비교한다.', '',
              '## 완료된 진척 간격', '',
              '| 환경 | 정책 | 도구 간격 중앙값 / 평균 (n) | 주요단계 간격 중앙값 / 평균 (n) | 미완료 꼬리(seed 1601→1604) |',
              '| --- | --- | --- | --- | --- |']
    for game in sorted({r['game'] for r in results}):
        for policy in COLORS:
            group = [r for r in results if r['game'] == game and r['policy'] == policy]
            cells = []
            for kind in ('tool', 'key'):
                values = [i['actions'] for r in group for i in r['intervals'] if i['kind'] == kind]
                cells.append(f'{statistics.median(values):g} / {statistics.mean(values):.2f} ({len(values)})')
            tails = ', '.join(str(r['trailing_no_progress_actions']) if r['tail_censored'] else '탈출' for r in group)
            lines.append(f'| {game} | {policy} | {cells[0]} | {cells[1]} | {tails} |')
    lines += ['', '## 해석', '',
              '- **SFT는 수집으로 이어지는 진척 간격이 짧다.** 도구 간격 중앙값은 1-1에서 23→4, 2-1에서 16→5, Test 3-2에서 25→13행동이다(Baseline→SFT). 다만 이는 완료된 사건의 간격이며, 보이지 않은 도구까지 수집했다고 뜻하지 않는다.',
              '- **SFT의 수집 개선이 모든 퍼즐의 안정적 해결로 이어지지는 않았다.** 2-1은 4/4 탈출하고 공통 성공 seed의 행동 수도 감소했지만, 1-1은 0/4로 하락했다. Test 3-2는 전부 실패했다.',
              '- **PPO는 전체 탈출 성과를 개선하지 못했다.** Baseline 5/12 대비 3/12이며, 2-1 주요단계 완료 간격 평균은 36.70→42.96행동이다. 짧게 끝난 일부 간격만 보면 놓칠 수 있는 긴 정체가 미완료 꼬리에 남는다.',
              '- 따라서 주 비교는 개별 seed의 **진척 지도 + 진척 간격 분포 + 미완료 구간**으로 하고, 탈출·힌트·첫 힌트 전 진척을 함께 읽는다. 이 결과만으로 SFT 일반화 성공, PPO 구현 오류, 학습 원인을 확정하지 않는다.', '',
              '## 실제 행동 근거: seed 1603', '',
              '| 2-1 사건 | Baseline | PPO | SFT |', '| --- | --- | --- | --- |',
              '| shoelaces + hook 조합 | 161 | 146 | 42 |',
              '| 조합 도구를 sewer에 적용 | 521 | 986 | 322 |',
              '| 탈출 | 1584 | 실패 | 1223 |', '',
              'PPO는 Baseline보다 조합을 먼저 했지만 실제 사용은 훨씬 늦었다. SFT 1-1/1603은 flashlight를 12행동에 수집했다(Baseline 79). 그런데 최종 19/24에서 종료했고 bathroom의 target_error click이 314회였고, 그중 대상 종류가 click에 맞지 않는 오류가 295회였다. 수집 속도와 이후 대상 선택·풀이를 구분해야 하는 사례다. 사례는 전체 효과의 인과 증명이 아니다. 원본 행 번호·행동·피드백은 case_evidence.json에 보존했다.', '',
              '## 그림과 원시 집계', '']
    for game in sorted({r['game'] for r in results}):
        lines += [f'### {game}', '', f'![진척 지도](progress_{game}.png)', '']
    lines += ['![완료 진척 간격](progress_intervals.png)', '', '![미완료 구간](unfinished_tails.png)', '',
              '- `episodes.csv`: 36시행별 지표 및 기존 오류/무효과 분류 횟수.',
              '- `intervals.csv`: 모든 완료 간격의 시작/끝 행동, 사건 종류, delta.',
              '- `metrics.json`: seed별 곡선·힌트·완료 간격·미완료 꼬리.',
              '- `validation.json`: 원본 위치·SHA256·검증 결과.',
              '- PNG는 보기용, 같은 이름의 PDF는 보고서 삽입용 벡터 그림.', '',
              '## 재현', '', '```bash',
              'cd /home/jaehyun/RL_Project',
              'uv run --script src/analyze_escape_policy_metrics.py --output /mnt/nas/jaehyun/RL_Project/logs/analysis/policy_metrics_20261205_recheck',
              '```', '',
              '원본 manifest·summary·events 및 게임 YAML을 읽기만 한다. 기존 산출물 덮어쓰기를 막기 위해 새 출력 폴더가 필요하다. 모델 환경을 바꾸지 않는 별도 uv script 환경이며 GPU를 사용하지 않는다.', '']
    (output / 'report.md').write_text('\n'.join(lines))


def cases(groups):
    evidence = []
    for policy, branches in groups.items():
        for game in ('game1-1-easy', 'game2-1-easy'):
            rows = branches[(game, 1603)]
            relevant = [r for r in rows if (r['key_steps_delta'] or r['tools_collected_delta'])]
            evidence.append({'policy': policy, 'game': game, 'seed': 1603,
                             'source': str(RUNS[policy] / 'events.jsonl'),
                             'progress_events': [dict(r, action_number=r['turn'] + 1) for r in relevant],
                             'bathroom_invalid_click_type': sum(r['feedback'] == 'Error raised during reaction: Invalid action type during click detected in scene bathroom. Nothing happens.' for r in rows),
                             'bathroom_target_error_clicks': sum(r['scene_before'] == 'bathroom' and r['action_outcome'] == 'target_error' and (r['action'] or '').startswith('click(') for r in rows)})
    return evidence


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, required=True)
    args = parser.parse_args()
    require(not args.output.exists(), '산출물 덮어쓰기 금지: 새 --output 경로를 사용하세요.')
    baseline = json.loads((RUNS['Baseline'] / 'manifest.json').read_text())
    totals = {g: totals_from_yaml(ROOT / 'EscapeBench/data' / f'{g}.yaml') for g in baseline['games']}
    results, all_groups, audits = [], {}, {}
    for policy, path in RUNS.items():
        group, rows, audit = read_run(path, policy, totals, baseline)
        results.extend(group); all_groups[policy] = rows; audits[policy] = audit
        print(f'{policy}: {len(group)} trajectories / {sum(r["total_steps"] for r in group)} actions validated', flush=True)
    require(len(results) == 36 and sum(r['total_steps'] for r in results) == 67020, '고정 평가 표본 수 불일치')
    # 사례의 보고서 수치도 이번 실행에서 다시 검증한다.
    evidence = cases(all_groups)
    sft_case = next(e for e in evidence if e['policy'] == 'SFT' and e['game'] == 'game1-1-easy')
    require(sft_case['bathroom_target_error_clicks'] == 314 and sft_case['bathroom_invalid_click_type'] == 295, '사례 오류 집계 불일치')
    for policy, craft_at, apply_at in [('Baseline', 161, 521), ('PPO', 146, 986), ('SFT', 42, 322)]:
        rows = all_groups[policy][('game2-1-easy', 1603)]
        for at, verb, word in [(craft_at, 'craft(', 'shoelace'), (apply_at, 'apply(', 'sewer')]:
            r = rows[at-1]
            require(r['action'].startswith(verb) and r['key_steps_delta'] > 0 and word in json.dumps(r['action_targets']).lower(), '사례 이벤트 불일치')
    for policy, at in [('Baseline', 79), ('SFT', 12)]:
        r = all_groups[policy][('game1-1-easy', 1603)][at-1]
        require(r['tools_collected_delta'] > 0 and 'flashlight' in json.dumps(r['new_tools']).lower(), '손전등 수집 사례 불일치')
    args.output.mkdir(parents=True)
    dump(args.output / 'metrics.json', results)
    interval_rows, episode_rows = [], []
    for r in results:
        episode = {k: v for k, v in r.items() if not isinstance(v, (list, dict))}
        for kind in ('format_error', 'target_error', 'no_effect'):
            episode[kind] = r['outcomes'].get(kind, 0)
        episode_rows.append(episode)
        for interval in r['intervals']:
            interval_rows.append({k: r[k] for k in ('policy', 'game', 'seed')} | interval)
    write_csv(args.output / 'episodes.csv', episode_rows)
    write_csv(args.output / 'intervals.csv', interval_rows)
    dump(args.output / 'case_evidence.json', evidence)
    audits['analyzer_sha256'] = file_hash(Path(__file__))
    audits['yaml_sha256'] = {g: file_hash(ROOT / 'EscapeBench/data' / f'{g}.yaml') for g in totals}
    audits['totals'] = totals
    audits['validated_trajectories'] = len(results)
    audits['validated_actions'] = sum(r['total_steps'] for r in results)
    dump(args.output / 'validation.json', audits)
    plots(results, args.output)
    report(results, audits, args.output)
    print(f'Completed: {args.output / "report.md"}', flush=True)


if __name__ == '__main__':
    main()
