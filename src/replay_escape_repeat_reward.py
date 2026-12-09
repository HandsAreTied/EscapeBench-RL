"""고정된 기존 궤적을 원본 CPU 게임에서 재생하여 새 감점만 재채점한다."""

import argparse
from collections import Counter
import contextlib
import io
import json
from pathlib import Path

from escape_loop_reward import LoopRewardTracker
from escape_repeat_reward import RepeatRewardTracker
from escape_observation_memo import MemoEpisode
import play_escape_qwen35_9b_goal as goal


def replay(run):
    run = Path(run)
    metadata = json.loads((run/'manifest.json').read_text())
    settings = metadata['settings']
    if metadata.get('game') != 'game1-1-easy':
        raise ValueError('현재 재생기는 game1-1-easy만 검증합니다')
    # 전체 게임 동결 평가 한 궤적만 지원한다. 학습 전후/여러 seed를 합치지 않는다.
    rows=[]
    with (run/'events.jsonl').open() as stream:
        for line in stream:
            row=json.loads(line)
            if row.get('event')=='step':
                rows.append(row)
    if not rows or [r['turn'] for r in rows] != list(range(len(rows))):
        raise ValueError('단일 완결 궤적의 연속 턴이 아닙니다')
    episode=MemoEpisode(goal.runner.REPO_DIR/'data/game1-1-easy.yaml')
    options=dict(penalty=settings['loop_penalty'],window=settings['loop_window'],
                 visit_threshold=settings['loop_visit_threshold'])
    baseline=LoopRewardTracker(episode.game,**options)
    revised=RepeatRewardTracker(episode.game,**options)
    old_total,new_total=0.,0.
    penalized=[]
    outcomes=Counter()
    for row in rows:
        observation=episode.game.describe()
        expected=row['observation'].split('\n\nTraining hint:',1)[0]
        if observation != expected:
            raise ValueError(f"관찰 재생 불일치: turn={row['turn']}")
        revised.repeat.observe(observation)
        if row['action_outcome']=='memo':
            result=dict(row)
        else:
            with contextlib.redirect_stdout(io.StringIO()):
                result=goal.runner.react_to_output(episode.game,row['output_without_eos'],
                    truncated=row['generation_truncated'],thinking=False)
            for key in ('action','action_outcome','error_type','scene_before','scene_after',
                        'action_targets','key_steps','tools_collected','actual_escape'):
                if result[key] != row[key]:
                    raise ValueError(f"게임 재생 불일치: turn={row['turn']}, {key}")
        original=baseline.score(episode.game,result)
        scored=revised.score(episode.game,result)
        if abs(original['reward']-row['reward'])>1e-8:
            raise ValueError(f"기존 보상 재현 실패: turn={row['turn']}")
        old_total+=original['reward'];new_total+=scored['reward']
        if scored['repeat_detected']:
            penalized.append(dict(turn=row['turn'],action=row['action'],scene=row['scene_before'],
                                  targets=row['action_targets'],count=scored['repeat_count']))
        outcomes[row['action_outcome']]+=1
    return dict(run=str(run),turns=len(rows),model=metadata['model'],
        events_sha256=goal.sha256(run/'events.jsonl'),source_sha256={
            name:goal.sha256(goal.WORKSPACE/'src'/name)
            for name in ('escape_repeat_reward.py','replay_escape_repeat_reward.py')},
        original_reward=round(old_total,8),revised_reward=round(new_total,8),
        repeat_penalized=len(penalized),additional_penalty=round(new_total-old_total,8),
        key_steps=rows[-1]['key_steps'],actual_escape=rows[-1]['actual_escape'],
        outcomes=dict(outcomes),examples=penalized[:8],
        environment_replay_verified=True,original_reward_verified=True,
        note='같은 행동 궤적의 재채점이며 새 정책의 성능 예측/학습 결과가 아니다.')


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs',type=Path,nargs='+')
    parser.add_argument('--output',type=Path,required=True)
    args=parser.parse_args()
    if args.output.exists():
        parser.error('기존 결과를 덮어쓰지 않습니다')
    results=[replay(run) for run in args.runs]
    args.output.parent.mkdir(parents=True,exist_ok=True)
    args.output.write_text(json.dumps(results,ensure_ascii=False,indent=2))
    print(json.dumps(results,ensure_ascii=False,indent=2))


if __name__=='__main__':
    main()
