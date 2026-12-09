"""노션 템플릿처럼 제목·표·목록으로 재배치한 평가용 프롬프트."""

import json

import escape_concise_thinking as concise
from escape_repeat_reward import RepeatMemoEpisode

MODE = 'structured_thinking_v1'
REFERENCE_RUN = concise.thinking.goal.LOG_ROOT/'ppo_followup/20261125_233800_27b57e5d'
REFERENCE_SHA256 = 'f173c50aa95341060cf14142a4581b82b52f476a03cc1da6c823e42dbad859e5'


def structured_instruction():
    # 기존 안내의 모든 문장을 보존하고 표시 구조만 바꾼다.
    original = concise.concise_instruction()
    intro, body = original.split('Available commands:\n', 1)
    commands, rules = body.split('\n\n', 1)
    interaction, reasoning = rules.split(concise.CONCISE_RULE, 1)
    output = reasoning.removesuffix(concise.STOP_RULE).strip()
    rows, notes = [], []
    for line in commands.splitlines():
        if line.startswith('For input,'):
            notes.append(line)
        else:
            command, description = line.split(': ', 1)
            rows.append(f'| `{command}` | {description} |')
    def bullets(text):
        return '\n'.join('- '+line for line in text.strip().splitlines())
    return ('# Room Escape Agent\n\n## Goal and observations\n'+intro.strip()
            +'\n\n## Available commands\n| Command | Function |\n| --- | --- |\n'
            +'\n'.join(rows)+'\n\n'+bullets('\n'.join(notes))
            +'\n\n## Interaction rules\n'+bullets(interaction)
            +'\n\n## Thinking rules\n'+bullets(concise.CONCISE_RULE)
            +'\n\n## Final answer format\n'+output+'\n'+concise.STOP_RULE.strip())


class StructuredMixin:
    def inputs(self, tokenizer, args):
        observation = self.game.describe()
        self.memo.observe(observation, self.turn)
        self.memo_tokenizer = tokenizer
        if self.current_hint():
            observation += '\n\n' + self.current_hint()['text']
        retained = list(self.history[-args.memory:]) if args.memory else []
        dropped = len(self.history) - len(retained)
        while True:
            content = (structured_instruction() + '\nRecent action history:\n'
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


class StructuredMemoEpisode(StructuredMixin, concise.ConciseMemoEpisode):
    pass


class StructuredRepeatMemoEpisode(StructuredMixin, concise.ConciseRepeatMemoEpisode):
    pass


def validation_view(previous, current, mode):
    if (not current['settings'].get('structured_prompt')
            or current['instruction'] != structured_instruction()
            or 'src/escape_structured_prompt.py' not in current['source_sha256']):
        raise ValueError('허용되지 않은 템플릿 안내 전환입니다')
    return concise.validation_view(previous,
        dict(current, instruction=concise.concise_instruction()), mode)


def read_comparison(current, origin):
    if current['instruction'] != structured_instruction():
        raise ValueError('실제 템플릿 안내가 다릅니다')
    comparison = concise.read_comparison(
        dict(current, instruction=concise.concise_instruction()), origin)
    path = REFERENCE_RUN/'manifest.json'
    if concise.thinking.goal.sha256(path) != REFERENCE_SHA256:
        raise ValueError('job1093 비교 기록이 변경됐습니다')
    previous = json.loads(path.read_text())
    if (previous['instruction'] != concise.concise_instruction()
            or previous['policy_origin']['sha256'] != origin['sha256']
            or previous['reward'] != current['reward']
            or previous['source_sha256']['src/escape_concise_thinking.py'] != current['source_sha256']['src/escape_concise_thinking.py']):
        raise ValueError('job1093과 정책/보상/짧은 추론 안내 소스가 다릅니다')
    for key in concise.thinking.goal.EVAL_KEYS:
        if key != 'eval_turns' and previous['settings'][key] != current['settings'][key]:
            raise ValueError(f'job1093 비교 설정 불일치: {key}')
    comparison['concise_reference'] = dict(run=str(REFERENCE_RUN), manifest_sha256=REFERENCE_SHA256,
        eval_turns=previous['settings']['eval_turns'], instruction=previous['instruction'])
    comparison['reasoning_prompt'] = MODE
    comparison['scope'] = '동일 짧은 추론 지침을 제목/표/목록으로 재배치; 생성/파서/보상 유지'
    return comparison
