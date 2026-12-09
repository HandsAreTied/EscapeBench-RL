"""공개 피드백의 연속 실패에 따라 다음 한 턴만 Thinking을 사용하는 동결 평가."""

import copy
import hashlib
import json

import torch

import escape_structured_prompt as structured
from escape_input_protocol import InputMemoEpisode, InputRepeatMemoEpisode
from escape_repeat_reward import RepeatMemoEpisode
from escape_thinking_eval import split_thinking

MODE = 'adaptive_thinking_v1'
OFF_TOKENS, ON_TOKENS, INPUT_TOKENS = 256, 2048, 3840
trainer = structured.concise.thinking.goal.trainer


def instruction(thinking):
    text = structured.structured_instruction()
    if thinking:
        return text
    start = text.index('## Thinking rules\n')
    end = text.index('## Final answer format\n', start)
    return text[:start] + text[end:]


def policy_settings(threshold):
    return dict(mode=MODE, threshold=threshold, default_thinking=False, on_turns=1,
        trigger='consecutive_public_format_error_or_environment_error_or_nothing_happens',
        reset='every_nonfailure_off_turn_and_every_on_turn',
        off_max_new_tokens=OFF_TOKENS, on_max_new_tokens=ON_TOKENS, input_budget=INPUT_TOKENS,
        controller='code', training_allowed=False)


class ReasoningController:
    def __init__(self, threshold=3):
        if type(threshold) is not int or not 1 <= threshold <= 100:
            raise ValueError('reasoning_trigger는1~100의정수여야합니다')
        self.threshold, self.streak = threshold, 0

    @property
    def thinking(self):
        return self.streak >= self.threshold

    def finish(self, *, parse_error, action, feedback):
        # 보상/게임상태/진척카운터를 받지 않고 모델에게도 보이는 정보만 판정한다.
        before, thinking = self.streak, self.thinking
        if parse_error:
            failure = 'format_error'
        elif action == 'memo()':
            failure = None
        elif feedback.startswith('Error raised during reaction:'):
            failure = 'environment_error'
        elif 'nothing happens' in feedback.lower():
            failure = 'no_effect'
        else:
            failure = None
        self.streak = 0 if thinking or failure is None else before + 1
        return dict(mode=MODE, controller='code', thinking=thinking, threshold=self.threshold,
            trigger_reason='failure_threshold' if thinking else 'default_off',
            failure_streak_before=before, observed_failure=failure,
            failure_streak_after=self.streak, next_thinking=self.thinking,
            max_new_tokens=ON_TOKENS if thinking else OFF_TOKENS,
            context_limit=INPUT_TOKENS+(ON_TOKENS if thinking else OFF_TOKENS),
            input_budget=INPUT_TOKENS)


def turn_args(args, thinking):
    selected = copy.copy(args)
    selected.thinking = thinking
    selected.max_new_tokens = ON_TOKENS if thinking else OFF_TOKENS
    selected.context_limit = INPUT_TOKENS + selected.max_new_tokens
    return selected


class AdaptiveMixin:
    def __init__(self, *args, reasoning_trigger=3, **kwargs):
        super().__init__(*args, **kwargs)
        self.reasoning_controller = ReasoningController(reasoning_trigger)
        self.prepared_turn = None
        self.finished_turn = None
        self.reasoning_on_turns = 0

    def inputs(self, tokenizer, args):
        thinking = self.reasoning_controller.thinking
        expected_tokens = ON_TOKENS if thinking else OFF_TOKENS
        if (args.thinking != thinking or args.max_new_tokens != expected_tokens
                or args.context_limit != INPUT_TOKENS+expected_tokens):
            raise ValueError('선택한턴모드와입력/출력예산이일치하지않습니다')
        self.prepared_turn = self.turn
        observation = self.game.describe()
        self.memo.observe(observation, self.turn)
        self.memo_tokenizer = tokenizer
        if self.current_hint():
            observation += '\n\n' + self.current_hint()['text']
        retained = list(self.history[-args.memory:]) if args.memory else []
        dropped = len(self.history)-len(retained)
        while True:
            content = (instruction(thinking)+'\nRecent action history:\n'
                +json.dumps(retained,ensure_ascii=False,indent=2)
                +'\n\nCurrent observation:\n'+observation)
            messages = [dict(role='user',content=content)]
            prompt = tokenizer.apply_chat_template(messages,tokenize=False,
                add_generation_prompt=True,enable_thinking=thinking)
            suffix = '<think>\n' if thinking else '<think>\n\n</think>\n\n'
            if not prompt.endswith(suffix):
                raise ValueError('선택한턴모드와Thinking템플릿이다릅니다')
            inputs = tokenizer(prompt,return_tensors='pt',add_special_tokens=False)
            if inputs['input_ids'].shape[1] <= INPUT_TOKENS:
                if isinstance(self,RepeatMemoEpisode):
                    self.tracker.repeat.observe(observation)
                return observation,messages,prompt,inputs,dropped
            if not retained:
                raise ValueError('현재관찰과안내가입력예산을초과했습니다')
            retained.pop(0);dropped += 1

    def react_to_output(self, game, output, truncated=False, thinking=False):
        if self.prepared_turn != self.turn or self.finished_turn == self.turn:
            raise ValueError('선택모드입력준비없이또는같은턴에두번행동할수없습니다')
        active = self.reasoning_controller.thinking
        if active:
            reasoning,final,error = split_thinking(output,truncated)
            result = super().react_to_output(game,'' if error else final,thinking=False)
            result.update(reasoning=reasoning,final_answer=final)
            if error:
                result.update(parse_error=error,
                    feedback='No action was executed. Finish reasoning with </think>, then output '
                             'exactly one line: Action: COMMAND. Finish within the output limit.')
        else:
            result = super().react_to_output(game,output,truncated=truncated,thinking=False)
        audit = self.reasoning_controller.finish(parse_error=result['parse_error'],
            action=result['action'],feedback=result['feedback'])
        self.finished_turn = self.turn
        self.reasoning_on_turns += int(active)
        result.update(thinking=active,reasoning_mode=MODE,adaptive_reasoning=audit)
        return result

    def summary(self):
        return dict(super().summary(),reasoning_on_turns=self.reasoning_on_turns,
            reasoning_off_turns=self.turn-self.reasoning_on_turns,
            reasoning_trigger=self.reasoning_controller.threshold,
            failure_streak=self.reasoning_controller.streak,
            next_thinking=self.reasoning_controller.thinking)


class AdaptiveMemoEpisode(AdaptiveMixin,InputMemoEpisode):
    pass


class AdaptiveRepeatMemoEpisode(AdaptiveMixin,InputRepeatMemoEpisode):
    pass


def evaluate(model, head, tokenizer, generation, args, log, game_path, phase, *, episode_factory):
    if not args.eval_checkpoint or not args.adaptive_thinking or any(p.requires_grad for p in model.parameters()):
        raise ValueError('선택적Thinking은동결체크포인트평가전용입니다')
    summaries = []
    for seed in args.eval_seeds:
        torch.manual_seed(seed)
        use_hints = args.eval_hints
        episode = episode_factory(game_path,hint_stuck_turns=args.hint_stuck_turns if use_hints else 0,
            hint_window_turns=args.hint_window_turns if use_hints else 10,
            eval_hints=use_hints,**trainer.episode_reward_options(args))
        for _ in range(args.eval_turns):
            selected = turn_args(args,episode.reasoning_controller.thinking)
            selected_generation = copy.deepcopy(generation)
            selected_generation.max_new_tokens = selected.max_new_tokens
            trainer.collect_turn(model,head,tokenizer,selected_generation,episode,selected,log,
                                 phase,seed,training=False)
            if trainer.actual_escape(episode.game):
                break
        summary = dict(phase=phase,seed=seed,evaluation_hints=use_hints,**episode.summary())
        summaries.append(summary)
        log('evaluation',**summary)
    return summaries


def cpu_inputs(episode,tokenizer,args):
    """초기OFF와 합성실패로 전환한ON의 실제 템플릿을 CPU에서 검사한다."""
    checks = {}
    for active in (False,True):
        if active:
            for _ in range(args.reasoning_trigger):
                episode.reasoning_controller.finish(parse_error='cpu_fixture',action=None,feedback='No action was executed.')
        selected = turn_args(args,active)
        _,messages,prompt,inputs,dropped = episode.inputs(tokenizer,selected)
        if not messages[0]['content'].startswith(instruction(active)+'\nRecent action history:'):
            raise ValueError('선택모드의실제입력과안내기록이다릅니다')
        checks['on' if active else 'off'] = dict(input_tokens=inputs['input_ids'].shape[1],
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),dropped_history_turns=dropped,
            thinking=active,max_new_tokens=selected.max_new_tokens,context_limit=selected.context_limit)
    return checks


def validation_view(previous,current,mode):
    settings = current['settings']
    threshold = settings.get('reasoning_trigger')
    ReasoningController(threshold)
    if (mode!='evaluate' or not settings.get('adaptive_thinking')
            or current.get('generation_protocol')!=MODE
            or current.get('adaptive_reasoning')!=policy_settings(threshold)
            or current.get('instruction_by_mode')!={'off':instruction(False),'on':instruction(True)}
            or current['instruction']!=instruction(True)
            or 'src/escape_adaptive_thinking.py' not in current['source_sha256']):
        raise ValueError('허용되지않은선택적Thinking전환입니다')
    return structured.validation_view(previous,dict(current,generation_protocol=None),mode)


def read_comparison(current,origin):
    comparison = structured.read_comparison(current,origin)
    comparison['adaptive_reasoning'] = policy_settings(current['settings']['reasoning_trigger'])
    comparison['scope'] = '공개실패연속횟수에따른OFF/ON전환;구조화안내/OFF256·ON2048예산;정책·보상유지'
    return comparison
