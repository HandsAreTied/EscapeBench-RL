"""동결 평가용 추론256/명령64 분리 생성. 주입 경계와 모델 출력을 구분한다."""

import copy
from functools import partial
import json
import time

import torch

import escape_thinking_eval as thinking

MODE = 'thinking_256_action_64_v1'
THINKING_TOKENS = 256
ACTION_TOKENS = 64
# 최대 모델 생성320 + 강제 종료1 + 구분자1. 관찰/이력 예산은3840 유지.
OUTPUT_TOKENS = 322
CONTEXT_TOKENS = 4162
REFERENCE_RUN = thinking.goal.LOG_ROOT/'ppo_followup/20261125_201306_fe6aa863'
REFERENCE_SHA256 = '3f5caa3d02edd87be938d02f98212b1dc2b243f7b47ddcad0f8c3e29b3d4b619'


def tokenizer_boundaries(tokenizer):
    tokens = {}
    for name, text in [('start','<think>'),('end','</think>'),('separator','\n\n')]:
        ids = tokenizer.encode(text, add_special_tokens=False)
        if len(ids) != 1 or tokenizer.decode(ids, skip_special_tokens=False) != text:
            raise ValueError(f'고정 토크나이저의 경계 표현이 다릅니다: {name}')
        tokens[name] = ids[0]
    if len(set(tokens.values())) != 3:
        raise ValueError('Thinking 경계 토큰이 중복됐습니다')
    return tokens


class BudgetGenerator:
    def __init__(self, model, tokenizer):
        if any(p.requires_grad for p in model.parameters()):
            raise ValueError('분리 생성은 동결 평가 전용입니다')
        self.model, self.tokenizer = model, tokenizer
        self.boundaries = tokenizer_boundaries(tokenizer)
        self.last_generation = None

    def eval(self):
        self.model.eval()
        return self

    @torch.no_grad()
    def generate(self, *, input_ids, generation_config, attention_mask=None):
        self.last_generation = None
        if input_ids.ndim != 2 or input_ids.shape[0] != 1:
            raise ValueError('분리 생성은 단일 에피소드 배치만 지원합니다')
        if generation_config.max_new_tokens != OUTPUT_TOKENS:
            raise ValueError('분리 생성의 전체 응답 예산이 다릅니다')
        eos = generation_config.eos_token_id
        eos = set(eos if isinstance(eos, (list, tuple)) else [eos])
        if None in eos or eos.intersection(self.boundaries.values()):
            raise ValueError('대화 종료와 추론 경계 토큰이 충돌합니다')
        mask = attention_mask if attention_mask is not None else torch.ones_like(input_ids)
        stage1 = copy.deepcopy(generation_config)
        stage1.max_new_tokens = THINKING_TOKENS
        stage1.eos_token_id = [self.boundaries['end']]
        stage1.forced_eos_token_id = None
        # 추론 단계의 대화 조기종료/중첩 시작을 막고 첫 종료경계에서 멈춘다.
        stage1.suppress_tokens = sorted(set(stage1.suppress_tokens or []) | eos | {self.boundaries['start']})
        tick = time.monotonic()
        first = self.model.generate(input_ids=input_ids, attention_mask=mask, generation_config=stage1)
        reasoning = first[0, input_ids.shape[1]:].tolist()
        reasoning_seconds = time.monotonic()-tick
        if (not torch.equal(first[:, :input_ids.shape[1]], input_ids)
                or not 1 <= len(reasoning) <= THINKING_TOKENS
                or any(t in eos or t == self.boundaries['start'] for t in reasoning)
                or self.boundaries['end'] in reasoning[:-1]):
            raise ValueError('추론 생성 결과가 경계 규칙을 위반했습니다')
        natural = reasoning[-1] == self.boundaries['end']
        if not natural and len(reasoning) != THINKING_TOKENS:
            raise ValueError('예산 소진/추론 종료 전 생성이 중단됐습니다')
        injected = ([] if natural else [self.boundaries['end']]) + [self.boundaries['separator']]
        prefix = torch.cat([first, input_ids.new_tensor([injected])], dim=1)
        final_mask = torch.cat([mask, mask.new_ones((1, prefix.shape[1]-input_ids.shape[1]))], dim=1)
        stage2 = copy.deepcopy(generation_config)
        stage2.max_new_tokens = ACTION_TOKENS
        # 최종 답 단계는 추론 블록을 다시 열거나 닫을 수 없다.
        stage2.suppress_tokens = sorted(set(stage2.suppress_tokens or []) |
                                       {self.boundaries['start'], self.boundaries['end']})
        tick = time.monotonic()
        output = self.model.generate(input_ids=prefix, attention_mask=final_mask, generation_config=stage2)
        final = output[0, prefix.shape[1]:].tolist()
        final_seconds = time.monotonic()-tick
        if (not torch.equal(output[:, :prefix.shape[1]], prefix)
                or not 1 <= len(final) <= ACTION_TOKENS
                or any(t in (self.boundaries['start'], self.boundaries['end']) for t in final)
                or any(t in eos for t in final[:-1])):
            raise ValueError('최종 명령 생성 결과가 경계 규칙을 위반했습니다')
        stopped = final[-1] in eos
        if not stopped and len(final) != ACTION_TOKENS:
            raise ValueError('최종 명령이 종료/예산 소진 전에 중단됐습니다')
        response = output[0, input_ids.shape[1]:].tolist()
        self.last_generation = dict(mode=MODE, thinking_budget=THINKING_TOKENS, action_budget=ACTION_TOKENS,
            forced_thinking_end=not natural, natural_thinking_end=natural,
            reasoning_content_tokens=len(reasoning)-int(natural), reasoning_generated_tokens=len(reasoning),
            final_generated_tokens=len(final), model_generated_tokens=len(reasoning)+len(final),
            assembled_response_tokens=len(response), final_generation_truncated=not stopped,
            reasoning_generated_token_ids=reasoning, final_generated_token_ids=final,
            injected_token_ids=injected, injected_after_reasoning_tokens=len(reasoning),
            raw_model_reasoning=self.tokenizer.decode(reasoning, skip_special_tokens=False),
            raw_model_final=self.tokenizer.decode(final, skip_special_tokens=False),
            response_token_ids=response, reasoning_seconds=reasoning_seconds, final_seconds=final_seconds)
        return output

    def enrich_log(self, event, fields):
        if event != 'step':
            return fields
        audit = self.last_generation
        if audit is None or fields['response_token_ids'] != audit['response_token_ids']:
            raise ValueError('수집기 응답과 분리 생성 감사 기록이 다릅니다')
        return dict(fields, budget_generation=audit, generated_tokens=audit['model_generated_tokens'],
                    generation_truncated=audit['final_generation_truncated'],
                    raw_output_kind='assembled_response_including_logged_runtime_tokens')


class BudgetMixin:
    def __init__(self, *args, generation_state=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.generation_state = generation_state

    def react_to_output(self, game, output, truncated=False, thinking=False):
        audit = None if self.generation_state is None else self.generation_state.last_generation
        if audit is None:
            raise ValueError('분리 생성의 최종 단계 종료 정보가 없습니다')
        # 전체 길이가 짧더라도 최종 명령만64토큰에서 잘린 경우 반드시 실행을 막는다.
        result = super().react_to_output(game, output,
            truncated=audit['final_generation_truncated'], thinking=True)
        result['reasoning_mode'] = MODE
        return result


class BudgetMemoEpisode(BudgetMixin, thinking.ThinkingMemoEpisode):
    pass


class BudgetRepeatMemoEpisode(BudgetMixin, thinking.ThinkingRepeatMemoEpisode):
    pass


def evaluate(model, head, tokenizer, generation, args, log, game_path, phase, *, episode_factory):
    generator = BudgetGenerator(model, tokenizer)
    def write(event, **fields):
        log(event, **generator.enrich_log(event, fields))
    return thinking.goal.trainer.evaluate(generator, head, tokenizer, generation, args, write, game_path,
        phase, episode_factory=partial(episode_factory, generation_state=generator))


def validation_view(previous, current, mode):
    settings = current['settings']
    if (mode != 'evaluate' or not current.get('thinking')
            or settings.get('thinking_budget') != THINKING_TOKENS
            or settings.get('action_budget') != ACTION_TOKENS
            or settings['max_new_tokens'] != OUTPUT_TOKENS or settings['context_limit'] != CONTEXT_TOKENS
            or current.get('generation_protocol') != MODE
            or 'src/escape_budget_eval.py' not in current['source_sha256']):
        raise ValueError('허용되지 않은 분리 예산 전환입니다')
    return thinking.validation_view(previous, dict(current, settings=dict(settings,
        max_new_tokens=thinking.OUTPUT_TOKENS, context_limit=thinking.CONTEXT_TOKENS)), mode)


def read_comparison(current, origin):
    comparison = thinking.read_comparison(current, origin)
    path = REFERENCE_RUN/'manifest.json'
    if thinking.goal.sha256(path) != REFERENCE_SHA256:
        raise ValueError('Thinking2048 비교 기록이 변경됐습니다')
    previous = json.loads(path.read_text())
    if (previous['instruction'] != current['instruction'] or previous['reward'] != current['reward']
            or previous['policy_origin']['sha256'] != origin['sha256']
            or previous['source_sha256']['src/escape_thinking_eval.py'] != current['source_sha256']['src/escape_thinking_eval.py']):
        raise ValueError('Thinking2048과 정책/안내/보상/파서가 다릅니다')
    comparison['thinking_reference'] = dict(run=str(REFERENCE_RUN),manifest_sha256=REFERENCE_SHA256,
        eval_turns=previous['settings']['eval_turns'],output_tokens=previous['settings']['max_new_tokens'])
    comparison['generation_protocol'] = MODE
    comparison['scope'] = '동일 Thinking 정책·안내의 추론256/명령64 분리 생성; 강제경계/단계별 생성 기록'
    return comparison
