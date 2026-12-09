"""새 힌트 첫 노출 턴의 추론 및 출력 예산 비교. 기존 선택적 실행기는 보존한다."""
import copy
import hashlib
import json
import torch

import escape_adaptive_thinking as adaptive
import train_escape_ppo_qwen35_9b_followup as followup

MODE='hint_thinking_v1'
INPUT_TOKENS=3840
OFF_TOKENS=256


class HintController(adaptive.ReasoningController):
    def __init__(self):
        super().__init__(3)
        self.active=False

    @property
    def thinking(self):return self.active

    def finish(self, **feedback):
        audit=super().finish(**feedback)
        self.streak=0
        self.active=False
        audit.update(threshold=None,trigger_reason='new_hint' if audit['thinking'] else 'default_off',
            failure_streak_before=0,failure_streak_after=0,next_thinking=None,
            next_mode_selection='next_prompt_hint_state')
        return audit


def policy_settings(args):
    return dict(mode=MODE,controller='code',reasoning_policy=args.reasoning_policy,
        trigger='first_exposure_of_each_hint' if args.reasoning_policy=='hint' else 'three_consecutive_public_failures',
        off_max_new_tokens=OFF_TOKENS,on_max_new_tokens=args.on_tokens,input_budget=INPUT_TOKENS,
        on_turns=1,training_allowed=False,
        hint_reissue_counts_as_new=True if args.reasoning_policy=='hint' else None)


class ProbeEpisode(adaptive.AdaptiveRepeatMemoEpisode):
    def __init__(self,*args,reasoning_policy='hint',on_tokens=4192,**kwargs):
        super().__init__(*args,**kwargs)
        if reasoning_policy not in ('hint','failure') or on_tokens not in (2048,4192):
            raise ValueError('추론 전환/예산 설정이 잘못됐습니다')
        self.reasoning_policy,self.on_tokens=reasoning_policy,on_tokens
        if reasoning_policy=='hint':self.reasoning_controller=HintController()

    def fresh_hint(self):
        return bool(self.current_hint() and self.hints.remaining==self.hints.window_turns)

    def select(self,args):
        if self.reasoning_policy=='hint':self.reasoning_controller.active=self.fresh_hint()
        selected=copy.copy(args)
        selected.thinking=self.reasoning_controller.thinking
        selected.max_new_tokens=self.on_tokens if selected.thinking else OFF_TOKENS
        selected.context_limit=INPUT_TOKENS+selected.max_new_tokens
        return selected

    def inputs(self,tokenizer,args):
        expected=self.select(args)
        if any(getattr(args,k)!=getattr(expected,k) for k in ('thinking','max_new_tokens','context_limit')):
            raise ValueError('턴 모드와 입력/출력 예산이 다릅니다')
        self.prepared_turn=self.turn
        observation=self.game.describe()
        self.memo.observe(observation,self.turn)
        self.memo_tokenizer=tokenizer
        if self.current_hint():observation+='\n\n'+self.current_hint()['text']
        retained=list(self.history[-args.memory:]) if args.memory else []
        dropped=len(self.history)-len(retained)
        while True:
            content=(adaptive.instruction(args.thinking)+'\nRecent action history:\n'
                +json.dumps(retained,ensure_ascii=False,indent=2)+'\n\nCurrent observation:\n'+observation)
            messages=[dict(role='user',content=content)]
            prompt=tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True,
                enable_thinking=args.thinking)
            suffix='<think>\n' if args.thinking else '<think>\n\n</think>\n\n'
            if not prompt.endswith(suffix):raise ValueError('Thinking 템플릿 경계가 다릅니다')
            inputs=tokenizer(prompt,return_tensors='pt',add_special_tokens=False)
            if inputs['input_ids'].shape[1]<=INPUT_TOKENS:
                self.tracker.repeat.observe(observation)
                return observation,messages,prompt,inputs,dropped
            if not retained:raise ValueError('관찰/안내가 입력 예산을 초과했습니다')
            retained.pop(0);dropped+=1

    def react_to_output(self,game,output,truncated=False,thinking=False):
        fresh=self.fresh_hint()
        hint=self.current_hint()
        result=super().react_to_output(game,output,truncated=truncated,thinking=thinking)
        budget=self.on_tokens if result['thinking'] else OFF_TOKENS
        result['adaptive_reasoning'].update(mode=MODE,reasoning_policy=self.reasoning_policy,
            max_new_tokens=budget,context_limit=INPUT_TOKENS+budget,input_budget=INPUT_TOKENS,
            new_hint_exposure=fresh,hint_reference_index=hint.get('reference_index') if hint else None)
        result['reasoning_mode']=MODE
        return result

    def summary(self):
        result=super().summary()
        result.update(reasoning_policy=self.reasoning_policy,on_max_new_tokens=self.on_tokens)
        if self.reasoning_policy=='hint':
            result.update(reasoning_trigger='new_hint',next_thinking=self.fresh_hint())
        return result


def new_episode(game_path,args):
    return ProbeEpisode(game_path,hint_stuck_turns=args.hint_stuck_turns,hint_window_turns=args.hint_window_turns,
        eval_hints=args.eval_hints,reasoning_policy=args.reasoning_policy,on_tokens=args.on_tokens,
        repeat_penalty=args.repeat_penalty,repeat_threshold=args.repeat_threshold,
        **followup.trainer.episode_reward_options(args))


def evaluate(model,tokenizer,generation,args,log,game_path):
    if any(p.requires_grad for p in model.parameters()):raise ValueError('동결 평가만 지원합니다')
    summaries=[]
    for seed in args.eval_seeds:
        torch.manual_seed(seed)
        # 기존 대조와 동일하게 Python 난수도 seed별로 초기화한다.
        import random
        random.seed(seed)
        episode=new_episode(game_path,args)
        for _ in range(args.eval_turns):
            selected=episode.select(args)
            config=copy.deepcopy(generation);config.max_new_tokens=selected.max_new_tokens
            followup.trainer.collect_turn(model,None,tokenizer,config,episode,selected,log,'probe_eval',seed,training=False)
            if followup.trainer.actual_escape(episode.game):break
        result=dict(phase='probe_eval',seed=seed,evaluation_hints=args.eval_hints,**episode.summary())
        summaries.append(result);log('evaluation',**result)
    return summaries


def cpu_inputs(tokenizer,args,game_path):
    # 두 초기 입력을 각각 검사한다. 실제 실행에 합성 실패/힌트를 넣지 않는다.
    result={}
    for active in (False,True):
        ep=new_episode(game_path,args)
        if active:
            if args.reasoning_policy=='hint':
                ep.hints.active=dict(reference_index=-1,text='Training hint: CPU fixture.',kind='cpu_fixture')
                ep.hints.remaining=ep.hints.window_turns
            else:ep.reasoning_controller.streak=3
        selected=ep.select(args)
        _,_,prompt,inputs,dropped=ep.inputs(tokenizer,selected)
        result['on' if active else 'off']=dict(thinking=selected.thinking,input_tokens=inputs['input_ids'].shape[1],
            max_new_tokens=selected.max_new_tokens,context_limit=selected.context_limit,
            prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),dropped_history_turns=dropped)
    return result
