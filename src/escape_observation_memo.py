"""모델에게 공개된 장면·도구 설명만 기록하는 선택 조회 메모. GPU 코드는 없다."""

import json
import re

from train_escape_ppo_qwen35 import Episode, runner

MEMO_COMMAND = 'memo(): Read automatically recorded observations from earlier turns.\n'
PAGE_TOKENS = 1200


def memo_instruction():
    anchor = 'craft(BAG_TOOL_NUMBER, BAG_TOOL_NUMBER): Combine two tools in your bag.\n'
    if runner.USER_INSTRUCTION.count(anchor) != 1 or 'memo()' in runner.USER_INSTRUCTION:
        raise ValueError('메모 비교의 기본 지시문을 확인하세요')
    return runner.USER_INSTRUCTION.replace(anchor, anchor + MEMO_COMMAND)


class ObservationMemo:
    def __init__(self):
        self.records = {}
        self.cursor = 0

    def observe(self, observation, turn):
        # 힌트/행동 번호를 제거한 공개 텍스트만 이용한다. 게임 객체를 받지 않는다.
        public = observation.split('\n\nTraining hint:', 1)[0]
        scene = re.search(r"You are in the scene '([^']+)'", public)
        if scene is None or '\nPossible Actions:' not in public:
            raise ValueError('메모에 기록할 공개 관찰 형식이 다릅니다')
        description = public.split('\nPossible Actions:', 1)[0].removeprefix('Scene Description:\n').strip()
        entries = [(('scene', scene.group(1)), description)]
        bag = public.split('Tools in Bag:', 1)[-1] if 'Tools in Bag:' in public else ''
        for line in bag.splitlines():
            tool = re.fullmatch(r'<\d+> ([^:]+): (.*)', line)
            if tool:
                entries.append((('tool', tool[1]), tool[2]))
        for key, text in entries:
            if key not in self.records or self.records[key]['text'] != text:
                self.records[key] = dict(kind=key[0], name=key[1], turn=turn, text=text)
                self.cursor = 0

    def read(self, tokenizer):
        # 전체 기록을 보존하고 긴 조회만 페이지로 나눈다. 키워드/정답으로 선별하지 않는다.
        chunks = []
        for record in sorted(self.records.values(), key=lambda r: r['turn'], reverse=True):
            label = f"[{record['kind']}: {record['name']}; observed turn {record['turn']}]\n"
            ids = tokenizer.encode(label + record['text'], add_special_tokens=False)
            for offset in range(0, len(ids), PAGE_TOKENS - 128):
                chunks.append(tokenizer.decode(ids[offset:offset + PAGE_TOKENS - 128]))
        pages, current = [], ''
        for chunk in chunks:
            candidate = current + ('\n\n' if current else '') + chunk
            if current and len(tokenizer.encode(candidate, add_special_tokens=False)) > PAGE_TOKENS - 64:
                pages.append(current)
                current = chunk
            else:
                current = candidate
        pages.append(current or 'No observations recorded yet.')
        page = self.cursor % len(pages)
        self.cursor = (page + 1) % len(pages)
        text = (f'Recorded observations (page {page + 1}/{len(pages)}). '
                'These are past observations, not the current action list.\n' + pages[page])
        if len(pages) > 1:
            text += '\nUse memo() again to read the next page.'
        if len(tokenizer.encode(text, add_special_tokens=False)) > PAGE_TOKENS:
            raise ValueError('메모 페이지가 토큰 예산을 초과했습니다')
        return text, page + 1, len(pages)


class MemoEpisode(Episode):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.memo = ObservationMemo()
        self.memo_tokenizer = None

    def inputs(self, tokenizer, args):
        observation = self.game.describe()
        self.memo.observe(observation, self.turn)
        self.memo_tokenizer = tokenizer
        if self.current_hint():
            observation += '\n\n' + self.current_hint()['text']
        # 기존 prepare_inputs와 같은 이력/템플릿/길이 정책. 조회 결과만 행동 피드백에 남는다.
        retained = list(self.history[-args.memory:]) if args.memory else []
        dropped = len(self.history) - len(retained)
        while True:
            content = (memo_instruction() + '\nRecent action history:\n'
                       + json.dumps(retained, ensure_ascii=False, indent=2)
                       + '\n\nCurrent observation:\n' + observation)
            messages = [dict(role='user', content=content)]
            prompt = tokenizer.apply_chat_template(messages, tokenize=False,
                add_generation_prompt=True, enable_thinking=False)
            if not prompt.endswith('<think>\n\n</think>\n\n'):
                raise ValueError('Unexpected Qwen3.5 chat template suffix')
            inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
            if inputs['input_ids'].shape[1] + args.max_new_tokens <= args.context_limit:
                return observation, messages, prompt, inputs, dropped
            if not retained:
                raise ValueError('현재 관찰과 메모 지시문이 문맥 한도를 초과했습니다')
            retained.pop(0)
            dropped += 1

    def react_to_output(self, game, output, truncated=False, thinking=False):
        is_memo = (not truncated and not thinking and
                   re.fullmatch(r'(?:Action:[ \t]*)?memo\(\)', output.strip(), re.IGNORECASE))
        if not is_memo:
            return runner.react_to_output(game, output, truncated, thinking)
        text, page, pages = self.memo.read(self.memo_tokenizer)
        # game.react를 호출하지 않는다. 공통 collector가 점수·이력·턴·힌트를 한 번 갱신한다.
        return dict(reasoning='', final_answer=output.strip(), action='memo()', parse_error=None,
                    format_valid=True, action_targets=[], target_errors=[], error_type=None,
                    action_outcome='memo', engine_error=False, feedback=text,
                    scene_before=game.current_scene, scene_after=game.current_scene,
                    key_steps=runner.global_vars.count.key_steps,
                    tools_collected=runner.global_vars.count.tool_collected,
                    key_steps_delta=0, tools_collected_delta=0,
                    game_end_detected=False, actual_escape=runner.actual_escape(game),
                    memo_page=page, memo_pages=pages, memo_records=len(self.memo.records))

    def summary(self):
        result = super().summary()
        result.update(memo_queries=self.counts['memo'],
                      game_action_turns=self.turn - self.counts['memo'],
                      memo_records=len(self.memo.records))
        return result
