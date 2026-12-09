"""훈련 전용 장소·대상 힌트. 정답 행동을 실행하거나 암호를 제공하지 않는다."""

import json
import re


def read_reference(path):
    """공식 참조 파일의 연속된 JSON 객체를 읽는다."""
    text = path.read_text()
    decoder = json.JSONDecoder()
    entries = []
    while text.strip():
        entry, end = decoder.raw_decode(text.lstrip())
        entries.append(entry)
        text = text.lstrip()[end:]
    return entries


def split_action(action):
    match = re.fullmatch(r'(click|apply|craft|input)\((.*)\)', action.strip())
    if match is None:
        return None, []
    return match[1], [part.strip() for part in match[2].split(',')]


def reference_key(entry):
    verb, args = split_action(entry['action_answer'])
    if verb == 'craft':
        return verb, tuple(sorted(args)), None
    return verb, tuple(args), entry['position'].split(' -> ')[-1]


def result_key(result):
    verb, args = split_action(result.get('action') or '')
    names = [target['name'] for target in result.get('action_targets', [])]
    if verb == 'input' and args:
        names = [args[0], *names]
    if verb == 'craft':
        return verb, tuple(sorted(names)), None
    return verb, tuple(names), result['scene_before']


def weak_hint(entry, reference_index):
    verb, args = split_action(entry['action_answer'])
    if verb is None or not args:
        raise ValueError('알 수 없는 참조 행동입니다')
    if verb == 'craft':
        text = ('Training hint: Review the descriptions of the tools in your bag. '
                'An incomplete or unusable tool may become useful after its condition changes. '
                'Decide whether anything you have collected could help.')
    else:
        # 장소·대상만 공개한다. input의 정답 문자열과 apply의 도구명은 포함하지 않는다.
        text = (f"Training hint: Consider revisiting {entry['position']}. "
                f"Focus on {args[-1]}. Re-read its current description and recent feedback. "
                'Compare them with the tools and clues you have observed, and choose an action yourself.')
    return dict(reference_index=reference_index, text=text, kind='location_target_only')


class TrainingHints:
    def __init__(self, reference_path, stuck_turns=50, window_turns=10):
        if not 0 < window_turns <= stuck_turns:
            raise ValueError('힌트 노출 길이는 무진전 기준보다 길 수 없습니다')
        self.reference = read_reference(reference_path)
        self.stuck_turns = stuck_turns
        self.window_turns = window_turns
        self.completed = set()
        self.stalled = 0
        self.remaining = 0
        self.active = None

    def observe(self, result, scored):
        progressed = bool(scored['new_tools'] or scored['new_progress_count'] > 0
                          or scored['actual_escape'])
        if progressed:
            self.completed.add(result_key(result))
            self.stalled, self.remaining, self.active = 0, 0, None
            return
        self.stalled += 1
        if self.remaining:
            self.remaining -= 1
            if not self.remaining:
                self.active = None
        if self.stalled % self.stuck_turns == 0:
            for index, entry in enumerate(self.reference):
                if reference_key(entry) not in self.completed:
                    self.active = weak_hint(entry, index)
                    self.remaining = self.window_turns
                    break
