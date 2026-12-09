"""공개 실패 기록과 힌트 대조 지침을 독립 환경 배치로 평가한다. PPO 없음."""
import argparse
from collections import Counter, OrderedDict
from contextlib import contextmanager
import copy
import gc
import hashlib
import json
import math
import os
import re
from pathlib import Path
import signal
import time
import uuid

import torch
from transformers import LogitsProcessor, LogitsProcessorList, StoppingCriteria, StoppingCriteriaList
import play_escape_qwen35_9b_scenarios as base

GAME = 'game2-1-easy'
SOURCE = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/scenario_base/20261128_130401_game2-1-easy_02f0fa47')
CONDITIONS = ('baseline', 'rules', 'rules_memory')
PLAN_CONDITIONS = ('numbered_find_plan', 'numbered_find_plan_on')
AVAILABLE_CONDITIONS = (*CONDITIONS, 'location_hint', 'numbered_location', 'numbered_find', *PLAN_CONDITIONS)
RULES = '''\n## Grounding hints and learning from feedback
- Before choosing an action, compare your current scene with the scene named in the active hint. A location named in a hint is a destination to investigate, not the origin of an arbitrary item already in your bag.
- Match the exact scene and object names. Similar names do not establish that two objects are the same. If the hinted object is elsewhere, consider navigation using currently listed moves.
- Check the observed results of previous attempts. A failed action in the same observed state is evidence against repeating it without a new reason. Reconsider it if relevant conditions or information have changed.
- Keep these checks inside your reasoning when thinking is enabled. Preserve the required final command format.
'''


PLAN_MAX_CHARS = 256
PLAN_FORMAT = ("Your final answer must be exactly two lines:\n"
               "Plan: SHORT_PLAN\nAction: COMMAND\n"
               "Write your current goal and next steps in at most 256 characters on the Plan line. "
               "This replaces your saved plan for the next turn; use Plan: NONE to clear it.\n"
               "The saved plan is your own proposal, not an observed fact. "
               "COMMAND must be one command from Available commands. "
               "Only the Action command is executed. Stop immediately after the Action line.")


def plan_instruction(thinking, on_only=False):
    # 명령 목록은 유지하고 기존 한 줄 출력 안내만 두 줄 형식으로 교체한다.
    text = base.probe.adaptive.instruction(thinking)
    if on_only and not thinking:
        return text + ('\nThe saved plan is your own previous proposal, not an observed fact. '
                       'Read it when choosing your action. Do not output or update a Plan this turn.\n')
    prefix, _ = text.split('## Final answer format\n', 1)
    return prefix + '## Final answer format\n' + PLAN_FORMAT + '\n'


def plan_output(output, truncated, thinking):
    # 추론 안의 Plan/Action은 실행하지 않는다. 완결된 최종 두 줄만 분리한다.
    reasoning, final, error = '', output.strip(), None
    if thinking:
        reasoning, final, error = base.probe.adaptive.split_thinking(output, truncated)
    elif truncated:
        error = 'generation_truncated'
    elif '<think>' in final or '</think>' in final:
        error = 'unexpected_thinking_boundary'
    plan = None
    action = ''
    if not error:
        match = re.fullmatch(r'Plan:[ \t]*([^\r\n]+)\r?\n(Action:[ \t]*[^\r\n]+)', final)
        if not match:
            error = 'invalid_plan_format'
        else:
            plan, action = match.group(1).strip(), match.group(2)
            if not plan or len(plan) > PLAN_MAX_CHARS:
                error = 'invalid_plan_length'
            elif '<think>' in plan or '</think>' in plan:
                error = 'invalid_plan_format'
    # 오류 시 기존 미실행 경로로 보내 Reasoning 제어기의 턴 처리는 한 번만 수행한다.
    forwarded = '' if error else action
    if thinking:
        forwarded = reasoning + '</think>\n' + forwarded
    return dict(plan=plan, final=final, forwarded=forwarded, error=error)


def fragment_one_label(text):
    """고유 도구명 표시만 바꾼다. 일반 명사 fragment 및 2~4번은 그대로 둔다."""
    return re.sub(r'(there is |<\d+> |<applicable tool> |<interactable item> |collected a |applied )'
                  r'fragment(?=[:.\n]| to )', r'\g<1>fragment 1', text)


class FragmentOneGraph(base.runner.Graph):
    """엔진 식별자는 유지하고 모델이 보는 이름만 fragment 1로 통일한다."""
    def describe(self, *args, **kwargs):
        return fragment_one_label(super().describe(*args, **kwargs))

    def react(self, response):
        return fragment_one_label(super().react(response))


class FailureLedger:
    """공개 관찰·실제 대상 이름·피드백만 사용한다. 숨겨진 게임 상태 접근 없음."""
    def __init__(self):
        self.entries = OrderedDict()

    @staticmethod
    def signature(observation):
        public = observation.split('\n\nTraining hint:', 1)[0]
        # 행동 번호는 이동/수집으로 바뀌므로 설명과 가방의 이름을 기준으로 한다.
        import re
        description = public.split('\nPossible Actions:', 1)[0]
        bag = public.split('Tools in Bag:', 1)[-1]
        bag = re.sub(r'<\d+>', '', bag)
        return hashlib.sha256((description + '\n' + bag).encode()).hexdigest()

    def observe(self, observation, result, turn):
        if result['action_outcome'] != 'no_effect' or result.get('error_type'):
            return
        targets = result.get('action_targets', [])
        if not targets or any(not t.get('name') for t in targets):
            return
        command = result['action'].split('(', 1)[0]
        names = [(t['source'], t['name']) for t in targets]
        if command == 'craft':
            names.sort()
        text = result['action'][6:-1].rsplit(',', 1)[0] if command == 'input' else None
        semantic = dict(scene=result['scene_before'], command=command, targets=names, text=text)
        key = (self.signature(observation), json.dumps(semantic, sort_keys=True))
        old = self.entries.pop(key, {})
        self.entries[key] = dict(**semantic, attempts=old.get('attempts', 0)+1,
                                 last_turn=turn, feedback=result['feedback'][:220])
        while len(self.entries) > 128:
            self.entries.popitem(last=False)

    def relevant(self, observation):
        signature = self.signature(observation)
        return [v for (state, _), v in self.entries.items() if state == signature][-5:]


class Branch:
    def __init__(self, condition, seed, template, game=GAME):
        self.game_name = game
        self.condition, self.seed = condition, seed
        self.id = f'{condition}_{seed}'
        self.episode, self.globals, self.ledger = copy.deepcopy(template)
        if game == GAME and condition in ('numbered_location', 'numbered_find', *PLAN_CONDITIONS):
            self.episode.game.__class__ = FragmentOneGraph
            for memo in (self.episode.memo, self.episode.tracker.repeat.observations):
                records = {}
                for key, record in memo.records.items():
                    record['text'] = fragment_one_label(record['text'])
                    if key == ('tool', 'fragment'):
                        key = ('tool', 'fragment 1')
                        record['name'] = 'fragment 1'
                    records[key] = record
                memo.records = records
            for row in self.episode.history:
                row['feedback'] = fragment_one_label(row['feedback'])
        self.start_turn = self.episode.turn
        self.start_key_steps = self.globals['count'].key_steps
        self.steps = []
        self.generator = None
        self.saved_plan = None

    @contextmanager
    def activate(self):
        gv = base.runner.global_vars
        previous = {k: getattr(gv, k) for k in self.globals}
        try:
            for k, v in self.globals.items():
                setattr(gv, k, v)
            with base.scenario_context(self.game_name):
                yield
        finally:
            self.globals = {k: getattr(gv, k) for k in self.globals}
            for k, v in previous.items():
                setattr(gv, k, v)

    def prepare(self, tokenizer, cfg):
        with self.activate():
            ep = self.episode
            if self.condition in ('location_hint','numbered_location','numbered_find',*PLAN_CONDITIONS) and ep.current_hint():
                hint = ep.current_hint()
                reference = ep.hints.reference[hint['reference_index']]
                destination = reference['position'].split(' -> ')[-1]
                text = f'Training hint: Go to {destination}.'
                if self.condition in ('numbered_find',*PLAN_CONDITIONS):
                    # 원래 힌트에도 공개되던 대상만 사용하며 정답 입력/사용 도구는 주지 않는다.
                    from escape_training_hints import split_action
                    verb, arguments = split_action(reference['action_answer'])
                    if verb != 'craft':
                        target = 'fragment 1' if self.game_name == GAME and arguments[-1] == 'fragment' else arguments[-1]
                        text = f'Training hint: Go to {destination} and find {target}.'
                ep.hints.active = dict(reference_index=hint['reference_index'],
                                       text=text, kind=('destination_and_target' if self.condition in ('numbered_find',*PLAN_CONDITIONS)
                                                        else 'destination_only'), destination=destination)
            selected = ep.select(cfg)
            observation, messages, prompt, inputs, dropped = ep.inputs(tokenizer, selected)
            failures = []
            if self.condition in ('rules', 'rules_memory', *PLAN_CONDITIONS):
                retained = list(ep.history[-cfg.memory:]) if cfg.memory else []
                if self.condition in PLAN_CONDITIONS:
                    # 재생 원본 이력은 보존하되, 예전 출력 규격의 교정 문구만 입력에서 제외한다.
                    retained = [dict(row, feedback='No action was executed (format error under the earlier output format).')
                                if row['parse_error'] and 'exactly one line' in row['feedback'] else row
                                for row in retained]
                    if self.condition=='numbered_find_plan_on' and not selected.thinking:
                        retained = [dict(row, feedback='No action was executed (format error under the earlier output format).')
                                    if row['parse_error'] and 'exactly two lines' in row['feedback'] else row
                                    for row in retained]
                failures = self.ledger.relevant(observation) if self.condition == 'rules_memory' else []
                # 실패 요약은 최대512토큰, 전체 입력은 기존3840토큰 이내다.
                while failures and len(tokenizer.encode(json.dumps(failures), add_special_tokens=False)) > 512:
                    failures.pop(0)
                while True:
                    instruction = (plan_instruction(selected.thinking, self.condition=='numbered_find_plan_on')
                                   if self.condition in PLAN_CONDITIONS
                                   else base.probe.adaptive.instruction(selected.thinking) + RULES)
                    content = (instruction
                               + '\nRecent action history:\n' + json.dumps(retained, ensure_ascii=False, indent=2))
                    if self.condition == 'rules_memory':
                        content += '\nObserved failed attempts in this observed state:\n' + json.dumps(failures, ensure_ascii=False)
                    if self.condition in PLAN_CONDITIONS:
                        content += '\nSaved plan (your previous proposal):\n' + json.dumps(self.saved_plan, ensure_ascii=False)
                    content += '\n\nCurrent observation:\n' + observation
                    messages = [dict(role='user', content=content)]
                    prompt = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,
                                                           enable_thinking=selected.thinking)
                    inputs = tokenizer(prompt, return_tensors='pt', add_special_tokens=False)
                    if inputs['input_ids'].shape[1] <= base.probe.INPUT_TOKENS:
                        break
                    if retained:
                        retained.pop(0)
                    elif failures:
                        failures.pop(0)
                    else:
                        raise ValueError('관찰과 새 지침이 입력 예산을 초과했습니다')
                dropped = len(ep.history)-len(retained)
            return dict(branch=self, selected=selected, observation=observation, messages=messages,
                        prompt=prompt, ids=inputs['input_ids'][0].tolist(), dropped=dropped,
                        failures=failures, hint=copy.deepcopy(ep.current_hint()), plan_before=self.saved_plan)

    def commit(self, prepared, decoded, response, seconds, log=None):
        with self.activate():
            ep = self.episode
            if prepared['hint']:
                ep.hint_turns_seen += 1
                if ep.fresh_hint():
                    ep.hint_count += 1
            output = decoded['output_without_eos']
            envelope = None
            plan_update_allowed = (self.condition == 'numbered_find_plan' or
                                   (self.condition == 'numbered_find_plan_on' and prepared['selected'].thinking))
            if plan_update_allowed:
                envelope = plan_output(output, decoded['generation_truncated'], prepared['selected'].thinking)
                output = envelope['forwarded']
            result = ep.react_to_output(ep.game, output,
                                       truncated=decoded['generation_truncated'], thinking=False)
            if envelope is not None:
                if envelope['error']:
                    result['parse_error'] = envelope['error']
                if result['parse_error']:
                    result['feedback'] = ('No action was executed. Keep reasoning within the output limit; '
                                          'when thinking, close it with </think>. ' + PLAN_FORMAT)
                else:
                    self.saved_plan = None if envelope['plan'] == 'NONE' else envelope['plan']
                result.update(final_answer=envelope['final'], plan_before=prepared['plan_before'],
                              proposed_plan=envelope['plan'], plan_after=self.saved_plan,
                              plan_accepted=result['parse_error'] is None)
            if self.condition in PLAN_CONDITIONS:
                result['plan_update_allowed'] = plan_update_allowed
                if not plan_update_allowed:
                    result.update(plan_before=prepared['plan_before'], proposed_plan=None,
                                  plan_after=self.saved_plan, plan_accepted=False)
            scored = ep.tracker.score(ep.game, result)
            if result['engine_error'] and not result['target_errors']:
                raise RuntimeError(result['feedback'])
            if result['actual_escape'] != scored['actual_escape']:
                raise AssertionError('종료 판정 불일치')
            if result['action_outcome'] == 'memo' and (scored['reward'] or scored['new_progress_count']):
                raise AssertionError('메모가 보상/진척을 만들었습니다')
            event = dict(branch_id=self.id, condition=self.condition, seed=self.seed,
                         turn=ep.turn, hint=prepared['hint'], observation=prepared['observation'],
                         input_messages=prepared['messages'], input_token_ids=prepared['ids'],
                         prompt_sha256=hashlib.sha256(prepared['prompt'].encode()).hexdigest(),
                         response_token_ids=response, generated_tokens=len(response),
                         dropped_history_turns=prepared['dropped'], failure_records_shown=prepared['failures'],
                         batch_seconds=seconds, **decoded, **{**result, **scored})
            self.ledger.observe(prepared['observation'], result, ep.turn)
            ep.history.append(dict(position=result['scene_before'], action=result['action'],
                                   parse_error=result['parse_error'], feedback=result['feedback']))
            ep.counts[result['action_outcome']] += 1
            ep.total_reward += scored['reward']
            ep.turn += 1
            ep.hints.observe(result, scored)
            if log:
                self.steps.append({k: event[k] for k in ('turn','scene_before','scene_after','action',
                                                        'action_outcome','key_steps','actual_escape','repeat_detected')})
                log('step', **event)
            return event

    def summary(self):
        with self.activate():
            result = self.episode.summary()
        return dict(branch_id=self.id, condition=self.condition, seed=self.seed,
                    start_turn=self.start_turn, new_turns=len(self.steps),
                    reached_cloakroom=any(e['scene_after']=='cloakroom' for e in self.steps),
                    collected_fragment='fragment' in self.globals['bag'].tools,
                    new_key_steps=result['key_steps']-self.start_key_steps,
                    new_outcomes=dict(Counter(e['action_outcome'] for e in self.steps)),
                    new_repeat_count=sum(e['repeat_detected'] for e in self.steps),
                    saved_plan=self.saved_plan, cumulative_episode=result)


def replay_template(tokenizer, cfg):
    """첫 힌트 이전만 재생한다. 미래의 결과는 모델 입력에 넣지 않는다."""
    events = []
    with (SOURCE/'events.jsonl').open() as stream:
        for line in stream:
            e = json.loads(line)
            if e.get('event') == 'step':
                events.append(e)
                if e.get('hint'):
                    break
    boundary = events[-1]
    if boundary['turn'] != 155 or not boundary['thinking']:
        raise ValueError('참조하는 첫 힌트 경계가 변경됐습니다')
    gv = base.runner.global_vars
    previous = {k:getattr(gv,k) for k in ('bag','count','completed_acts')}
    try:
        with base.scenario_context(GAME):
            ep = base.probe.new_episode(base.paths(GAME)[0], cfg)
            state = {k:getattr(gv,k) for k in previous}
        branch = Branch('baseline', 0, (ep, state, FailureLedger()))
        for expected in events[:-1]:
            prep = branch.prepare(tokenizer, cfg)
            if hashlib.sha256(prep['prompt'].encode()).hexdigest() != expected['prompt_sha256']:
                raise AssertionError(f"재생 입력 불일치 turn={expected['turn']}")
            decoded = {k:expected[k] for k in ('raw_output','output_without_eos','stopped_on_eos',
                                             'stop_token_id','generation_truncated')}
            got = branch.commit(prep, decoded, expected['response_token_ids'], 0.)
            for k in ('action','feedback','key_steps','tools_collected','scene_after','parse_error'):
                if got[k] != expected[k]:
                    raise AssertionError(f"재생 결과 불일치 turn={expected['turn']} field={k}")
        prep = branch.prepare(tokenizer, cfg)
        if hashlib.sha256(prep['prompt'].encode()).hexdigest() != boundary['prompt_sha256']:
            raise AssertionError('최초 힌트 입력이 원본과 다릅니다')
        branch.episode.memo_tokenizer = None
        return (branch.episode, branch.globals, branch.ledger), boundary['prompt_sha256']
    finally:
        for k,v in previous.items():setattr(gv,k,v)


class IndependentSampler(LogitsProcessor):
    """각 분기 난수열을 배치 행 순서/다른 행 종료와 분리한다."""
    def __init__(self, generators, temperature, eos_ids):
        self.generators, self.temperature = generators, temperature
        self.eos_ids = set(eos_ids)
        self.finished = [False]*len(generators)

    def __call__(self, input_ids, scores):
        result = torch.full_like(scores, -float('inf'))
        for i, generator in enumerate(self.generators):
            if self.finished[i]:
                token = next(iter(self.eos_ids))
            else:
                probs = torch.softmax(scores[i].float()/self.temperature, dim=-1)
                token = int(torch.multinomial(probs, 1, generator=generator).item())
                self.finished[i] = token in self.eos_ids
            result[i, token] = 0
        return result


def padded_inputs(prepared, pad_id, device):
    width = max(len(p['ids']) for p in prepared)
    ids = torch.full((len(prepared), width), pad_id, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for i,p in enumerate(prepared):
        ids[i,-len(p['ids']):] = torch.tensor(p['ids'], device=device)
        mask[i,-len(p['ids']):] = 1
    return dict(input_ids=ids, attention_mask=mask)


class GenerationDeadline(TimeoutError):
    pass


class WallDeadline(StoppingCriteria):
    """시간 초과 응답은 환경에 제출하지 않고 배치 전체를 중단한다."""
    def __init__(self, deadline):
        self.deadline = deadline

    def check(self):
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise GenerationDeadline('생성 중 절대시간 제한')

    def __call__(self, input_ids, scores, **kwargs):
        self.check()
        return False


def generate_batch(model, tokenizer, generation, prepared, device='cuda', greedy=False, cap=None, deadline=None):
    if len({p['selected'].thinking for p in prepared}) != 1:
        raise ValueError('ON/OFF는 별도 배치로 생성합니다')
    timer = WallDeadline(deadline)
    timer.check()
    config = copy.deepcopy(generation)
    config.max_new_tokens = cap or prepared[0]['selected'].max_new_tokens
    config.do_sample = False
    config.temperature, config.top_p, config.top_k = 1., 1., 0
    inputs = padded_inputs(prepared, tokenizer.pad_token_id, device)
    processors = LogitsProcessorList()
    if not greedy:
        processors.append(IndependentSampler([p['branch'].generator for p in prepared], .7, config.eos_token_id))
    with torch.inference_mode():
        output = model.generate(**inputs, generation_config=config, logits_processor=processors,
                                stopping_criteria=StoppingCriteriaList([timer]))
    timer.check()
    responses = []
    for row in output[:,inputs['input_ids'].shape[1]:].tolist():
        # 배치 내 먼저 종료한 행에 붙은 pad를 환경 출력에 포함하지 않는다.
        end = next((i+1 for i,t in enumerate(row) if t in config.eos_token_id), len(row))
        response = row[:end]
        if not response:raise ValueError('빈 생성 응답')
        responses.append((base.runner.decode_response(tokenizer,response,config),response))
    return responses


def memory_stats():
    free,total = torch.cuda.mem_get_info()
    return dict(device_used_fraction=(total-free)/total, device_used_bytes=total-free,
                total_bytes=total, peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                peak_reserved_bytes=torch.cuda.max_memory_reserved())


def compare_greedy_scores(batch, singles, width, prepared, eos_ids):
    """동일 접두사에서 다음 토큰 분포를 비교한다. BF16 반올림과 큰 오류를 구별한다."""
    metrics=[]
    for i,(single,p) in enumerate(zip(singles,prepared)):
        batch_tokens=batch.sequences[i,width:].tolist()
        single_tokens=single.sequences[0,len(p['ids']):].tolist()
        def trim(tokens):
            end=next((j+1 for j,t in enumerate(tokens) if t in eos_ids),len(tokens))
            return tokens[:end]
        batch_tokens,single_tokens=trim(batch_tokens),trim(single_tokens)
        max_kl=max_delta=0.;checked=0
        for j,(left,right) in enumerate(zip(batch_tokens,single_tokens)):
            a=torch.log_softmax(batch.scores[j][i].float(),dim=-1)
            b=torch.log_softmax(single.scores[j][0].float(),dim=-1)
            if not torch.isfinite(a).all() or not torch.isfinite(b).all():
                raise ValueError('GPU 검증에서 비유한 logits가 발생했습니다')
            pa,pb=a.exp(),b.exp()
            symmetric_kl=float((.5*((pa*(a-b)).sum()+(pb*(b-a)).sum())).item())
            delta=float((pa-pb).abs().max().item())
            max_kl=max(max_kl,symmetric_kl);max_delta=max(max_delta,delta);checked+=1
            # 이후는 조건부 접두사가 달라서 같은 분포를 기대하면 안 된다.
            if left!=right or left in eos_ids:break
        metrics.append(dict(input_tokens=len(p['ids']),checked_positions=checked,
                            batch_tokens=batch_tokens,single_tokens=single_tokens,
                            exact_tokens=batch_tokens==single_tokens,
                            max_symmetric_kl=max_kl,max_probability_delta=max_delta,
                            passed=checked>0 and max_kl<.005 and max_delta<.02))
    return metrics


def gpu_smoke(model, tokenizer, generation, branches, cfg, log):
    for active in (False, True):
        clones = [copy.deepcopy(b) for b in (branches[0],branches[-1])]
        for b in clones:
            if not active:b.episode.hints.remaining-=1
        prepared = [b.prepare(tokenizer,cfg) for b in clones]
        config=copy.deepcopy(generation)
        config.max_new_tokens=12;config.do_sample=False
        inputs=padded_inputs(prepared,tokenizer.pad_token_id,'cuda')
        with torch.inference_mode():
            together=model.generate(**inputs,generation_config=config,return_dict_in_generate=True,output_scores=True)
            alone=[model.generate(**padded_inputs([p],tokenizer.pad_token_id,'cuda'),generation_config=config,
                                  return_dict_in_generate=True,output_scores=True) for p in prepared]
        metrics=compare_greedy_scores(together,alone,inputs['input_ids'].shape[1],prepared,config.eos_token_id)
        passed=all(m['passed'] for m in metrics)
        log('gpu_smoke', thinking=active, batch_size=2, tokens=12, passed=passed,
            comparison=metrics,thresholds=dict(symmetric_kl=.005,probability_delta=.02),**memory_stats())
        if not passed:
            raise AssertionError('GPU 배치/단독 다음 토큰 분포 불일치; 본 평가를 시작하지 않습니다')
    del clones,prepared,together,alone
    gc.collect();torch.cuda.empty_cache()


def main(argv=None):
    began=time.monotonic()
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check',action='store_true')
    parser.add_argument('--turns',type=int,default=64)
    parser.add_argument('--seeds',type=int,nargs='+',default=[1601,1602,1603,1604])
    parser.add_argument('--conditions',nargs='+',choices=AVAILABLE_CONDITIONS,
                        default=['numbered_find','numbered_find_plan'])
    parser.add_argument('--max_batch',type=int,default=12)
    parser.add_argument('--soft_minutes',type=float,default=100)
    parser.add_argument('--hard_minutes',type=float,default=None)
    parser.add_argument('--log_dir',type=Path,default=base.goal.LOG_ROOT/'batch_hint_probe')
    args=parser.parse_args(argv)
    if (not math.isfinite(args.soft_minutes) or args.soft_minutes<=0
            or (args.hard_minutes is not None and
                (not math.isfinite(args.hard_minutes) or args.hard_minutes<=args.soft_minutes))):
        parser.error('hard_minutes는 soft_minutes보다 커야 하고 두 값은 양의 유한수여야 합니다')
    deadline=began+args.hard_minutes*60 if args.hard_minutes is not None else None
    if (not 1<=args.turns<=2048 or not 1<=args.max_batch<=32
            or len(set(args.seeds))!=len(args.seeds)
            or len(set(args.conditions))!=len(args.conditions)):
        parser.error('잘못된 턴/배치/seed 설정')
    if not args.check and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        parser.error('GPU 실행에는 Slurm 할당이 필요합니다')
    torch.set_num_threads(4)
    cfg=base.settings(args.turns,0)
    tokenizer=base.AutoTokenizer.from_pretrained(base.goal.verified_snapshot(),local_files_only=True)
    template,boundary_hash=replay_template(tokenizer,cfg)
    branches=[Branch(c,s,template) for s in args.seeds for c in args.conditions]
    root=args.log_dir/(base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    hashes=base.archive(root,GAME)
    for name in ('scripts/run_escape_qwen35_9b_batch_probe.sh','tests/test_escape_batch_probe.py'):
        path=base.WORKSPACE/name;dest=root/'source'/name;dest.parent.mkdir(parents=True,exist_ok=True)
        import shutil
        shutil.copy2(path,dest);hashes[name]=base.goal.sha256(path)
    manifest=dict(mode='local_frozen_batch_ablation',policy_kind='base_model',adapter_loaded=False,
                  training_updates=0,game=GAME,source_run=str(SOURCE),source_events_sha256=base.goal.sha256(SOURCE/'events.jsonl'),
                  fork_turn=155,boundary_prompt_sha256=boundary_hash,settings=vars(cfg),
                  conditions=args.conditions,seeds=args.seeds,new_turns=args.turns,max_batch=args.max_batch,
                  time_budget=dict(soft_minutes=args.soft_minutes,hard_minutes=args.hard_minutes,
                                   clock_start='python_main_before_cpu_replay',
                                   partial_batch='discard_without_environment_turn_or_format_error'),
                  rules_enabled_conditions=[c for c in args.conditions if c in ('rules','rules_memory')],
                  failure_memory_enabled='rules_memory' in args.conditions,
                  location_hint='Go to DESTINATION. Only destination; no object or additional instructions.',
                  numbered_hint='Go to DESTINATION and find TARGET.',
                  public_name_alias={c:{'fragment':'fragment 1'} for c in args.conditions
                                     if c in ('numbered_location','numbered_find',*PLAN_CONDITIONS)},
                  plan_memory=dict(enabled_conditions=[c for c in args.conditions if c in PLAN_CONDITIONS],
                                   update_schedule={c:('ON_only' if c=='numbered_find_plan_on' else 'every_turn')
                                                    for c in args.conditions if c in PLAN_CONDITIONS},
                                   off_output={c:('Action_only' if c=='numbered_find_plan_on' else 'Plan_and_Action')
                                               for c in args.conditions if c in PLAN_CONDITIONS},
                                   max_chars=PLAN_MAX_CHARS, format=PLAN_FORMAT, extra_model_calls=0,
                                   update='valid_complete_final_output; preserve_on_parse_error; NONE_clears',
                                   exposure='every_turn_including_OFF; independent_of_history_window'),
                  rules=RULES,failure_memory='last5_matching_public_state;max512tokens;no_hidden_state',
                  memory_target_fraction=.8,sampling='independent_per_branch_generator_temperature0.7',
                  compute_dtype='float32',precision_reason='BF16 batch/solo distribution mismatch; identical FP32 for all conditions',
                  source_sha256=hashes,slurm_job_id=os.environ.get('SLURM_JOB_ID'),
                  input_protocol='quoted_input_v1',reward_usage='logging_only_no_updates',
                  limitation='local intervention after inspecting scenario2-1; not held-out/generalization or PPO evidence')
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Batch hint probe:',root,flush=True)
    if args.check:
        result=[]
        for b in branches:
            p=b.prepare(tokenizer,cfg)
            result.append(dict(branch_id=b.id,tokens=len(p['ids']),thinking=p['selected'].thinking,
                               failure_records=len(p['failures'])))
        (root/'preflight.json').write_text(json.dumps(result,indent=2));print(json.dumps(result),flush=True);return
    reason='error';batch_cap=2;batch_id=0
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    previous=signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(event=event,timestamp_kst=base.runner.now(),**fields),ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        log('start',**manifest)
        try:
            model,audit=base.runner.load_text_model(base.goal.verified_snapshot())
            # BF16 행렬 배치 형태별 오차를 줄인다. 모든 대조 조건에 동일 적용한다.
            model.float()
            base.goal.freeze_base_model(model)
            if any(p.requires_grad for p in model.parameters()) or getattr(model,'peft_config',None):
                raise ValueError('동결 원본만 허용합니다')
            generation=base.runner.make_generation_config(tokenizer,model,dict(max_new_tokens=4192,
                do_sample=False,top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
            gpu_smoke(model,tokenizer,generation,branches,cfg,log)
            for b in branches:b.generator=torch.Generator(device='cuda').manual_seed(b.seed)
            log('model_ready',trainable_parameters=0,compute_dtype=str(next(model.parameters()).dtype),loading_info=audit)
            while True:
                active=[b for b in branches if len(b.steps)<args.turns and not (b.steps and b.steps[-1]['actual_escape'])]
                if not active:reason='completed';break
                if time.monotonic()-began>args.soft_minutes*60:reason='soft_time_limit';break
                # 매 라운드 각 분기가 최대 한 번 진행한다. 긴 ON은 OFF와 섞지 않는다.
                groups={False:[],True:[]}
                for b in active:
                    p=b.prepare(tokenizer,cfg);groups[p['selected'].thinking].append(p)
                for thinking,pending in groups.items():
                    while pending:
                        if time.monotonic()-began>args.soft_minutes*60:
                            raise TimeoutError('평가 soft deadline')
                        batch=pending[:batch_cap]
                        rng=[p['branch'].generator.get_state() for p in batch]
                        tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
                        try:
                            responses=generate_batch(model,tokenizer,generation,batch,deadline=deadline)
                        except GenerationDeadline:
                            for p,state in zip(batch,rng):p['branch'].generator.set_state(state)
                            log('time_interrupted_batch',batch_id=batch_id,thinking=thinking,
                                branch_ids=[p['branch'].id for p in batch],environment_actions=0)
                            raise
                        except torch.cuda.OutOfMemoryError:
                            for p,state in zip(batch,rng):p['branch'].generator.set_state(state)
                            gc.collect();torch.cuda.empty_cache()
                            if len(batch)==1:raise
                            batch_cap=max(1,len(batch)//2)
                            log('oom_retry',batch_id=batch_id,next_batch_cap=batch_cap);continue
                        seconds=time.monotonic()-tick;stats=memory_stats()
                        for p,(decoded,response) in zip(batch,responses):
                            p['branch'].commit(p,decoded,response,seconds,log)
                        del pending[:len(batch)]
                        log('batch',batch_id=batch_id,size=len(batch),thinking=thinking,seconds=seconds,
                            total_generated_tokens=sum(len(r) for _,r in responses),**stats)
                        print(f'batch={batch_id} size={len(batch)} thinking={thinking} seconds={seconds:.1f} '
                              f'VRAM={stats["device_used_fraction"]:.1%} completed_turns={sum(len(b.steps) for b in branches)}',flush=True)
                        batch_id+=1
                        peak=max(stats['device_used_fraction'],stats['peak_reserved_bytes']/stats['total_bytes'])
                        if peak<.72:batch_cap=min(args.max_batch,batch_cap*2)
                        elif peak>.88:batch_cap=max(1,batch_cap//2)
                        if peak>.88:gc.collect();torch.cuda.empty_cache()
        except GenerationDeadline:
            reason='generation_time_limit'
        except TimeoutError:
            reason='soft_time_limit'
        except KeyboardInterrupt:
            reason='interrupted';raise SystemExit(130)
        except Exception as error:
            log('error',error_type=type(error).__name__,message=str(error));raise
        finally:
            summary=dict(reason=reason,elapsed_seconds=time.monotonic()-began,
                         evaluations=[b.summary() for b in branches],training_updates=0)
            (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
            log('end',**summary);signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':main()
