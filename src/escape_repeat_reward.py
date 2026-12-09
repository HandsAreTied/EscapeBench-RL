"""실제 대상과 공개 관찰로 동일 무효과 반복을 판정한다. 원본 환경은 변경하지 않는다."""

from collections import Counter
import hashlib
import json

from escape_loop_reward import LoopRewardTracker, world_signature
from escape_observation_memo import MemoEpisode, ObservationMemo


class RepeatFailureCounter:
    def __init__(self, penalty=-.01, threshold=3):
        if not -.05 <= penalty <= 0 or threshold < 2:
            raise ValueError('반복 감점/횟수 범위를 확인하세요')
        self.penalty, self.threshold = penalty, threshold
        self.counts = Counter()
        self.observations = ObservationMemo()
        self.seen_information = set()
        self.state = None
        self.penalized = 0
        self.information_resets = 0

    def observe(self, observation):
        self.observations.observe(observation, 0)
        # 예전에 본 설명으로 되돌아오는 것은 새 정보가 아니다. 힌트/번호/메모는 제외한다.
        information = {(key, value['text']) for key, value in self.observations.records.items()}
        novel = information - self.seen_information
        self.seen_information.update(information)
        if novel:
            self.counts.clear()
            self.information_resets += 1
        return bool(novel)

    @staticmethod
    def action_key(result):
        action = result['action']
        command, arguments = action.split('(', 1)
        command = command.lower()
        targets = tuple((t['source'], t['type'], t['name']) for t in result['action_targets'])
        expected = {'click': 1, 'apply': 2, 'craft': 2, 'input': 1}
        if command not in expected or len(targets) != expected[command] or any(t[2] is None for t in targets):
            raise ValueError('유효한 무효과 행동의 실제 대상이 누락됐습니다')
        # 원본 Bag.craft가 양 방향 조합을 검사하므로 역순도 같은 조합이다.
        if command == 'craft':
            targets = tuple(sorted(targets))
        text = arguments[:-1].rsplit(',', 1)[0].strip() if command == 'input' else None
        return result['scene_before'], command, targets, text

    def score(self, result, state):
        changed = self.state is not None and state != self.state
        if changed:
            self.counts.clear()
        self.state = state
        eligible = (result['action_outcome'] == 'no_effect' and not result.get('error_type')
                    and not changed and not result.get('new_tools')
                    and not result.get('new_progress_count'))
        count, key = 0, None
        if eligible:
            key = self.action_key(result)
            self.counts[key] += 1
            count = self.counts[key]
        detected = eligible and count >= self.threshold
        self.penalized += int(detected)
        return dict(repeat_no_effect=self.penalty if detected else 0., repeat_detected=detected,
                    repeat_count=count, repeat_state_changed=changed,
                    repeat_key_sha256=hashlib.sha256(json.dumps(key).encode()).hexdigest() if key else None)


class RepeatRewardTracker(LoopRewardTracker):
    def __init__(self, game, penalty=-.02, window=12, visit_threshold=3,
                 repeat_penalty=-.01, repeat_threshold=3):
        super().__init__(game, penalty, window, visit_threshold)
        self.repeat = RepeatFailureCounter(repeat_penalty, repeat_threshold)
        self.repeat.state = world_signature(game)

    def score(self, game, result):
        scored = super().score(game, result)
        extra = self.repeat.score({**result, **scored}, scored['loop_state_sha256'])
        cost = extra.pop('repeat_no_effect')
        scored['reward_components']['repeat_no_effect'] = cost
        scored['reward'] += cost
        scored.update(extra)
        return scored

    def settings(self):
        return dict(**super().settings(), repeat_penalty=self.repeat.penalty,
                    repeat_threshold=self.repeat.threshold,
                    repeat_rule='no_effect_only; semantic_targets; reset_on_world_change_or_novel_public_information; v1')


class RepeatMemoEpisode(MemoEpisode):
    def __init__(self, *args, repeat_penalty=-.01, repeat_threshold=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.tracker = RepeatRewardTracker(self.game, kwargs.get('loop_penalty', -.02),
            kwargs.get('loop_window', 12), kwargs.get('loop_visit_threshold', 3),
            repeat_penalty, repeat_threshold)

    def inputs(self, tokenizer, args):
        prepared = super().inputs(tokenizer, args)
        self.tracker.repeat.observe(prepared[0])
        return prepared

    def summary(self):
        return dict(**super().summary(), repeat_penalized=self.tracker.repeat.penalized)
