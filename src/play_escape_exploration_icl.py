"""원본 동결 모델에서 일반 탐색 지침의 효과를 짝지어 평가한다. 학습 없음."""
import copy
from contextlib import contextmanager
import hashlib
import json
from pathlib import Path
import re
import shutil
import sys

import play_escape_qwen35_9b_batch_scenarios as engine

ARMS = ('control', 'exploration')
TRAIN_GAMES = ('game1-1-easy', 'game2-1-easy')
RULES = '''## Exploration decisions
- Before leaving a scene, collect visible tools that are available to take and not already collected.
- Use the current descriptions and feedback to distinguish checked targets from unfinished checks. When nothing useful remains to do here, investigate an accessible unchecked target or passage.
- Revisit a blocked target when a relevant new tool, clue, or observed state change gives a reason to try again. Avoid repeating an unchanged, unproductive interaction.
- Use your Plan to retain the current exploration goal and important unfinished checks. If a needed earlier observation is missing from your current context, consult memo(). Do not assume an unseen location or unobserved result.

'''
BASE_PLAN = engine.batch.plan_instruction
BASE_ARCHIVE = engine.archive
BASE_SUMMARY = engine.summary
BASE_FUNCTIONS = {name:getattr(engine,name) for name in ('make_branches','archive','summary','smoke_inputs')}


def instruction(arm, thinking, on_only=False):
    text = BASE_PLAN(thinking,on_only)
    if arm == 'control':return text
    if arm != 'exploration':raise ValueError(arm)
    anchor='## Final answer format\n'
    if text.count(anchor)!=1:raise ValueError('지침 삽입 위치가 바뀌었습니다')
    return text.replace(anchor,RULES+anchor,1)


class ExplorationBranch(engine.ScenarioBranch):
    def __init__(self,game,seed,template,arm):
        if game not in TRAIN_GAMES or arm not in ARMS:raise ValueError('Train 대조 조건만 허용합니다')
        super().__init__(game,seed,template)
        self.arm=arm
        # 조건이 달라도 같은 게임/seed의 RNG를 유지한다. 가중치·환경 상태는 공유하지 않는다.
        self.id += '_'+arm
        self.observed_scenes=set()
        self.first_visible={}
        self.collection_delays=[]
        self.outcomes={}
        self.repeats=0

    @contextmanager
    def activate(self):
        previous=engine.batch.plan_instruction
        try:
            engine.batch.plan_instruction=lambda thinking,on_only=False:instruction(self.arm,thinking,on_only)
            with super().activate():yield
        finally:
            engine.batch.plan_instruction=previous

    def commit(self,prepared,decoded,response,seconds,log=None):
        def tagged(event,**fields):log(event,experiment_condition=self.arm,**fields)
        result=super().commit(prepared,decoded,response,seconds,tagged if log else None)
        self.observed_scenes.add(result['scene_before'])
        public=prepared['observation'].split('Possible Actions:',1)[0]
        for name in re.findall(r'there is ([^:\n]+):',public):
            self.first_visible.setdefault(name,result['turn'])
        if result['tools_collected_delta']>0:
            for target in result['action_targets']:
                if target['type']=='tool':
                    name=target['name']
                    if self.game_name=='game2-1-easy' and name=='fragment':name='fragment 1'
                    if name not in self.first_visible:raise ValueError('수집 도구의 공개 관찰을 찾지 못했습니다')
                    self.collection_delays.append(dict(tool=name,first_visible=self.first_visible[name],
                        collected_turn=result['turn'],delay=result['turn']-self.first_visible[name]))
        outcome=result['action_outcome'];self.outcomes[outcome]=self.outcomes.get(outcome,0)+1
        self.repeats+=bool(result['repeat_detected'])
        return dict(result,experiment_condition=self.arm)

    def result(self,turns,reason):
        result=super().result(turns,reason)
        return dict(result,experiment_condition=self.arm,observed_scene_count=len(self.observed_scenes),
            collection_delays=self.collection_delays,action_outcomes=self.outcomes,repeat_count=self.repeats)


def make_branches(games,seeds,cfg):
    if set(games)-set(TRAIN_GAMES):raise ValueError('Test3-2로 지침을 조정하지 않습니다')
    templates={g:engine.fresh_template(g,cfg) for g in games}
    return [ExplorationBranch(g,s,templates[g],arm) for s in seeds for g in games for arm in ARMS]


def smoke_inputs(branches,tokenizer,cfg,thinking):
    selected={}
    for b in branches:selected.setdefault((b.game_name,b.arm),b)
    clones=[copy.deepcopy(b) for b in selected.values()]
    for b in clones:
        if thinking:
            b.episode.hints.active=dict(reference_index=0,text='validation fixture',kind='fixture')
            b.episode.hints.remaining=b.episode.hints.window_turns
        else:
            b.episode.hints.active=None;b.episode.hints.remaining=0
    return [b.prepare(tokenizer,cfg) for b in clones]


def archive(root,games):
    hashes=BASE_ARCHIVE(root,games)
    for name in ('src/play_escape_exploration_icl.py','scripts/run_escape_exploration_icl.sh',
                 'tests/test_escape_exploration_icl.py'):
        path=engine.base.WORKSPACE/name;dest=root/'source'/name
        dest.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(path,dest)
        hashes[name]=engine.base.goal.sha256(path)
    metadata=dict(protocol='exploration_instruction_paired_v1',training_updates=0,policy='frozen_original',
        conditions=list(ARMS),branch_id_suffix_defines_condition=True,train_games=list(games),test_used=False,
        instruction_by_condition={arm:{mode:instruction(arm,on) for mode,on in [('off',False),('on',True)]} for arm in ARMS},
        paired_rng='same sha256(game_seed) RNG initialization across conditions',
        added_text=RULES,primary_scope='early exploration/collection diagnostic, not a full escape ability assessment',
        comparison='same game/seed/action horizon; time-censored results require a common horizon',
        metrics=['key_steps','tools_collected','observed_scene_count','collection_delay_among_collected_tools',
                 'no_effect','target_error','format_error','repeat_count','actual_escape'],
        main_manifest_note='Legacy manifest instruction_by_mode describes control; this file records both conditions.',
        confounds='Instruction length can change retained history under the same input budget; dropped_history_turns is logged.')
    (root/'experiment.json').write_text(json.dumps(metadata,ensure_ascii=False,indent=2)+'\n')
    print('Exploration ICL experiment:',root,flush=True)
    return hashes


def summary(branches,args,reason,elapsed,total_tokens,generation_seconds):
    report=BASE_SUMMARY(branches,args,reason,elapsed,total_tokens,generation_seconds)
    report['experiment_protocol']='exploration_instruction_paired_v1'
    report['by_condition']={}
    for arm in ARMS:
        rows=[r for r in report['evaluations'] if r['experiment_condition']==arm]
        report['by_condition'][arm]=dict(branches=len(rows),actual_escapes=sum(r['actual_escape'] for r in rows),
            total_turns=sum(r['turns'] for r in rows),evaluations=rows)
    report['common_observed_horizon']=min(r['turns'] for r in report['evaluations'])
    return report


@contextmanager
def installed():
    previous={name:getattr(engine,name) for name in BASE_FUNCTIONS}
    try:
        for name in previous:setattr(engine,name,globals()[name])
        yield
    finally:
        for name,value in previous.items():setattr(engine,name,value)


def main(argv=None):
    defaults=['--games',*TRAIN_GAMES,'--seeds','4101','4102','--turns','128','--max_batch','8',
              '--soft_minutes','53','--hard_minutes','57',
              '--log_dir',str(engine.base.goal.LOG_ROOT/'exploration_icl')]
    with installed():engine.main(defaults+(sys.argv[1:] if argv is None else argv))


if __name__=='__main__':main()
