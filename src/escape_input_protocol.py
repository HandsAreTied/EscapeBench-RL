"""평가용 문자열 표기 정규화. 정답과 원본 환경에는 접근하지 않는다."""

import json
import re

from escape_observation_memo import MemoEpisode, memo_instruction
from escape_repeat_reward import RepeatMemoEpisode
import play_escape_qwen35 as runner

PROTOCOL = 'quoted_input_v1'
INPUT_RULE = ('For input, TEXT may be unquoted or enclosed in one matching pair of single or double quotes; '
              'the outer quotes are not submitted. For example, input("AB123", 1) submits AB123.\n')


def input_instruction():
    anchor = 'input(TEXT, SCENE_ITEM_NUMBER): Submit a string to a scene item that accepts input.\n'
    instruction = memo_instruction()
    if instruction.count(anchor) != 1:
        raise ValueError('기준 input 안내가 변경됐습니다')
    return instruction.replace(anchor, anchor + INPUT_RULE)


def normalize_action(action):
    """이미 구조 검증된 명령에서 input의 경계 따옴표 한 쌍만 제거한다."""
    if not action.startswith('input('):
        return action
    text, target = action[6:-1].rsplit(',', 1)
    text = text.strip()
    quotes = "\"'"
    if text and (text[0] in quotes or text[-1] in quotes):
        if len(text) < 2 or text[0] not in quotes or text[-1] != text[0]:
            raise ValueError('unmatched_input_quotes')
        delimiter, text = text[0], text[1:-1]
        # 중첩/escape 표기를 추측해 해석하지 않는다. 내부 값은 그대로 전달한다.
        if delimiter in text or '\\' in text:
            raise ValueError('unsupported_input_quote_escape')
        if text != text.strip():
            raise ValueError('unsupported_input_boundary_whitespace')
    if not text:
        raise ValueError('empty_input_text')
    normalized = f'input({text}, {target.strip()})'
    if runner.parse_action(normalized)['action'] != normalized:
        raise ValueError('invalid_normalized_input')
    return normalized


def react_to_output(game, output, truncated=False, thinking=False):
    parsed = runner.parse_action(output, truncated, thinking)
    raw_action = (re.sub(r'^Action:[ \t]*', '', parsed['final_answer'], flags=re.IGNORECASE)
                  if parsed['action'] is not None else None)
    executed = parsed['action']
    if executed is not None:
        try:
            executed = normalize_action(executed)
        except ValueError as error:
            parsed.update(action=None, parse_error=str(error))
            executed = None
    # 빈 문자열은 기존의 미실행·형식 오류 경로를 쓴다. 정규화 후에만 환경으로 전달한다.
    result = runner.react_to_output(game, executed or '')
    result.update(reasoning=parsed['reasoning'], final_answer=parsed['final_answer'],
                  parse_error=parsed['parse_error'], raw_action=raw_action,
                  executed_action=executed, input_protocol=PROTOCOL,
                  action_normalized=executed is not None and executed != parsed['action'])
    if parsed['parse_error'] in ('unmatched_input_quotes', 'unsupported_input_quote_escape',
                                 'unsupported_input_boundary_whitespace', 'empty_input_text'):
        result['feedback'] = ('No action was executed. Use nonempty input text, unquoted or with one '
                              'matching outer quote pair. Nested or escaped quotes and leading/trailing '
                              'spaces inside quotes are not supported.')
    return result


class InputProtocolMixin:
    def inputs(self, tokenizer, args):
        observation = self.game.describe()
        self.memo.observe(observation, self.turn)
        self.memo_tokenizer = tokenizer
        if self.current_hint():
            observation += '\n\n' + self.current_hint()['text']
        # 기존 MemoEpisode와 같은 이력 제거/문맥 예산을 새 안내까지 포함해 적용한다.
        retained = list(self.history[-args.memory:]) if args.memory else []
        dropped = len(self.history) - len(retained)
        while True:
            content = (input_instruction() + '\nRecent action history:\n'
                       + json.dumps(retained, ensure_ascii=False, indent=2)
                       + '\n\nCurrent observation:\n' + observation)
            messages = [dict(role='user', content=content)]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            if not prompt.endswith('<think>\n\n</think>\n\n'):
                raise ValueError('Unexpected Qwen3.5 chat template suffix')
            inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
            if inputs['input_ids'].shape[1] + args.max_new_tokens <= args.context_limit:
                if isinstance(self, RepeatMemoEpisode):
                    self.tracker.repeat.observe(observation)
                return observation, messages, prompt, inputs, dropped
            if not retained:
                raise ValueError('현재 관찰과 입력 지시문이 문맥 한도를 초과했습니다')
            retained.pop(0)
            dropped += 1

    def react_to_output(self, game, output, truncated=False, thinking=False):
        if (not truncated and not thinking and
                re.fullmatch(r'(?:Action:[ \t]*)?memo\(\)', output.strip(), re.IGNORECASE)):
            result = super().react_to_output(game, output, truncated, thinking)
            result.update(raw_action=re.sub(r'^Action:[ \t]*', '', output.strip(), flags=re.IGNORECASE),
                          executed_action='memo()', input_protocol=PROTOCOL, action_normalized=False)
            return result
        return react_to_output(game, output, truncated, thinking)


class InputMemoEpisode(InputProtocolMixin, MemoEpisode):
    pass


class InputRepeatMemoEpisode(InputProtocolMixin, RepeatMemoEpisode):
    pass
