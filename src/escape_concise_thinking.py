"""프롬프트로 짧은 추론을 요청하는 동결 평가. 토큰 경계는 강제하지 않는다."""

import json

import escape_thinking_eval as thinking
from escape_repeat_reward import RepeatMemoEpisode

MODE = 'concise_thinking_v1'
REFERENCE_RUN = thinking.goal.LOG_ROOT/'ppo_followup/20261125_201306_fe6aa863'
REFERENCE_SHA256 = '3f5caa3d02edd87be938d02f98212b1dc2b243f7b47ddcad0f8c3e29b3d4b619'
CONCISE_RULE = ('Keep your reasoning to at most three short sentences.\n'
                'Focus only on the clues needed to choose your next action.\n'
                'Finish the thinking section before giving the final answer.\n')
STOP_RULE = '\nStop immediately after that line.'


def concise_instruction():
    original = thinking.thinking_instruction()
    if original.count(thinking.THINKING_RULE) != 1:
        raise ValueError('기존 Thinking 안내가 변경됐습니다')
    return original.replace(thinking.THINKING_RULE, CONCISE_RULE) + STOP_RULE


class ConciseMixin:
    def inputs(self, tokenizer, args):
        observation = self.game.describe()
        self.memo.observe(observation, self.turn)
        self.memo_tokenizer = tokenizer
        if self.current_hint():
            observation += '\n\n' + self.current_hint()['text']
        retained = list(self.history[-args.memory:]) if args.memory else []
        dropped = len(self.history) - len(retained)
        while True:
            content = (concise_instruction() + '\nRecent action history:\n'
                       + json.dumps(retained, ensure_ascii=False, indent=2)
                       + '\n\nCurrent observation:\n' + observation)
            messages = [dict(role='user', content=content)]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=True)
            if not prompt.endswith('<think>\n'):
                raise ValueError('Thinking 템플릿 접미사가 다릅니다')
            inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
            if inputs['input_ids'].shape[1] + args.max_new_tokens <= args.context_limit:
                if isinstance(self, RepeatMemoEpisode):
                    self.tracker.repeat.observe(observation)
                return observation, messages, prompt, inputs, dropped
            if not retained:
                raise ValueError('현재 관찰과 Thinking 안내가 입력 예산을 초과했습니다')
            retained.pop(0)
            dropped += 1


    def react_to_output(self, game, output, truncated=False, thinking=False):
        result = super().react_to_output(game, output, truncated=truncated, thinking=thinking)
        result['reasoning_mode'] = MODE
        return result


class ConciseMemoEpisode(ConciseMixin, thinking.ThinkingMemoEpisode):
    pass


class ConciseRepeatMemoEpisode(ConciseMixin, thinking.ThinkingRepeatMemoEpisode):
    pass


def validation_view(previous, current, mode):
    settings = current['settings']
    if (mode != 'evaluate' or not current.get('thinking')
            or not settings.get('concise_thinking')
            or settings.get('thinking_budget') is not None
            or settings.get('action_budget') is not None
            or current.get('generation_protocol') is not None
            or current['instruction'] != concise_instruction()
            or 'src/escape_concise_thinking.py' not in current['source_sha256']):
        raise ValueError('허용되지 않은 짧은 추론 안내 전환입니다')
    return thinking.validation_view(previous,
        dict(current, instruction=thinking.thinking_instruction()), mode)


def read_comparison(current, origin):
    comparison = thinking.read_comparison(current, origin)
    path = REFERENCE_RUN/'manifest.json'
    if thinking.goal.sha256(path) != REFERENCE_SHA256:
        raise ValueError('Thinking2048 비교 기록이 변경됐습니다')
    previous = json.loads(path.read_text())
    if (previous['instruction'] != thinking.thinking_instruction()
            or current['instruction'] != concise_instruction()
            or previous['reward'] != current['reward']
            or previous['policy_origin']['sha256'] != origin['sha256']
            or previous['source_sha256']['src/escape_thinking_eval.py'] != current['source_sha256']['src/escape_thinking_eval.py']):
        raise ValueError('Thinking2048과 정책/기준 안내/보상/파서가 다릅니다')
    for key in thinking.goal.EVAL_KEYS:
        if key != 'eval_turns' and previous['settings'][key] != current['settings'][key]:
            raise ValueError(f'Thinking2048 비교 설정 불일치: {key}')
    comparison['thinking_reference'] = dict(run=str(REFERENCE_RUN), manifest_sha256=REFERENCE_SHA256,
        eval_turns=previous['settings']['eval_turns'], instruction=previous['instruction'])
    comparison['reasoning_prompt'] = MODE
    comparison['scope'] = '동일 Thinking 단일 생성/정책/파서에서 짧은 추론 안내만 변경; 문장 수는 소프트 제약'
    return comparison
