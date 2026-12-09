"""동결 정책의 Thinking 평가. 추론 본문은 실행하거나 행동 이력으로 전달하지 않는다."""

import json

import play_escape_qwen35_9b_goal as goal
from escape_input_protocol import PROTOCOL, input_instruction, InputMemoEpisode, InputRepeatMemoEpisode
from escape_repeat_reward import RepeatMemoEpisode

MODE = 'thinking_v1'
OUTPUT_TOKENS = 2048
CONTEXT_TOKENS = 5888
REFERENCE_RUN = goal.LOG_ROOT/'ppo_followup/20261125_144952_155fd5c3'
REFERENCE_SHA256 = '2a23a0bbbd7639ebac3c9e808a4a46731e445ef36089dd53fd220455e2c1223d'
THINKING_RULE = 'Reason within the thinking section, then close it with </think>.\n'


def thinking_instruction():
    anchor = 'Your final answer must be exactly one line:\n'
    instruction = input_instruction()
    if instruction.count(anchor) != 1:
        raise ValueError('기준 최종 출력 안내가 변경됐습니다')
    return instruction.replace(anchor, THINKING_RULE + anchor)


def split_thinking(output, truncated=False):
    text = output.strip()
    if text.startswith('<think>'):
        text = text[len('<think>'):].lstrip()
    if truncated:
        return '', '', 'generation_truncated'
    if text.count('</think>') != 1 or '<think>' in text:
        return '', '', 'invalid_thinking_boundary'
    reasoning, final = text.split('</think>', 1)
    return reasoning.strip(), final.strip(), None


class ThinkingMixin:
    def inputs(self, tokenizer, args):
        observation = self.game.describe()
        self.memo.observe(observation, self.turn)
        self.memo_tokenizer = tokenizer
        if self.current_hint():
            observation += '\n\n' + self.current_hint()['text']
        retained = list(self.history[-args.memory:]) if args.memory else []
        dropped = len(self.history) - len(retained)
        while True:
            content = (thinking_instruction() + '\nRecent action history:\n'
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
        # 공통 수집기의 thinking=False 인자 대신 이 에피소드의 명시적 모드를 따른다.
        reasoning, final, error = split_thinking(output, truncated)
        result = super().react_to_output(game, '' if error else final, thinking=False)
        result.update(reasoning=reasoning, final_answer=final, thinking=True, reasoning_mode=MODE)
        if error:
            result.update(parse_error=error,
                feedback='No action was executed. Finish reasoning with </think>, then output '
                         'exactly one line: Action: COMMAND. Finish within the output limit.')
        return result


class ThinkingMemoEpisode(ThinkingMixin, InputMemoEpisode):
    pass


class ThinkingRepeatMemoEpisode(ThinkingMixin, InputRepeatMemoEpisode):
    pass


def validation_view(previous, current, mode):
    """허용된 차이를 먼저 검사하고 기존 보호 검증에 전달할 설정 사본을 만든다."""
    settings = current['settings']
    if (mode != 'evaluate' or previous.get('thinking', False)
            or not settings.get('thinking') or settings.get('smoke')
            or current.get('input_protocol') != PROTOCOL
            or current['instruction'] != thinking_instruction()
            or settings['max_new_tokens'] != OUTPUT_TOKENS
            or settings['context_limit'] != CONTEXT_TOKENS
            or previous['settings']['max_new_tokens'] != 256
            or previous['settings']['context_limit'] != 4096
            or not 1 <= settings['eval_turns'] <= previous['settings']['eval_turns']
            or 'src/escape_thinking_eval.py' not in current['source_sha256']):
        raise ValueError('허용되지 않은 Thinking 평가 전환입니다')
    # 모드 안내/출력 예산/짧은 진단 길이 외 설정·보상·공통 소스 검사는 그대로 수행한다.
    return dict(current, thinking=False, instruction=input_instruction(), settings=dict(settings,
        max_new_tokens=256, context_limit=4096, eval_turns=previous['settings']['eval_turns']))


def read_comparison(current, origin):
    path = REFERENCE_RUN/'manifest.json'
    if goal.sha256(path) != REFERENCE_SHA256:
        raise ValueError('Non-Thinking 비교 기준 manifest가 변경됐습니다')
    previous = json.loads(path.read_text())
    if (previous['thinking'] or previous['instruction'] != input_instruction()
            or previous['policy_origin']['sha256'] != origin['sha256']
            or previous['reward'] != current['reward']):
        raise ValueError('job927과 정책/입력 안내/보상이 다릅니다')
    protected = ['src/'+name for name in goal.SHARED_SOURCES]
    protected += ['src/escape_input_protocol.py', 'src/escape_repeat_reward.py']
    for name in protected:
        if previous['source_sha256'][name] != current['source_sha256'][name]:
            raise ValueError(f'job927 비교 소스 불일치: {name}')
    for key in goal.EVAL_KEYS:
        if key not in ('max_new_tokens', 'context_limit', 'eval_turns'):
            if previous['settings'][key] != current['settings'][key]:
                raise ValueError(f'job927 비교 설정 불일치: {key}')
    return dict(run=str(REFERENCE_RUN), manifest_sha256=REFERENCE_SHA256,
        same_checkpoint=True, same_input_budget=3840,
        changed_settings={key:dict(before=previous['settings'][key], after=current['settings'][key])
                          for key in ('max_new_tokens', 'context_limit', 'eval_turns')},
        scope='Thinking 모드/출력 안내/생성 예산 비교; 짧은 진단은 전체2048턴 결과와 구분')
