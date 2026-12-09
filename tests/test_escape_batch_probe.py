"""실제 과거 로그 재생, 환경 격리, 독립 난수, 배치 padding/종료를 검증한다."""
import contextlib
import collections
import copy
import io
import json
import unittest
from unittest.mock import patch
from types import SimpleNamespace

import torch
from transformers import GenerationConfig, LlamaConfig, LlamaForCausalLM
import play_escape_qwen35_9b_batch_probe as entry


class BatchProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer=entry.base.AutoTokenizer.from_pretrained(entry.base.goal.verified_snapshot(),local_files_only=True)
        cls.cfg=entry.base.settings(64,1601)
        with contextlib.redirect_stdout(io.StringIO()):
            cls.template,cls.boundary_hash=entry.replay_template(cls.tokenizer,cls.cfg)

    def test_replayed_boundary_and_conditions(self):
        hashes=[]
        for condition in entry.CONDITIONS:
            branch=entry.Branch(condition,1601,self.template)
            p=branch.prepare(self.tokenizer,self.cfg)
            hashes.append(entry.hashlib.sha256(p['prompt'].encode()).hexdigest())
            self.assertTrue(p['selected'].thinking)
            self.assertLessEqual(len(p['ids']),3840)
            self.assertEqual(branch.episode.turn,155)
            self.assertEqual(branch.globals['count'].key_steps,2)
            self.assertIn('cloakroom',p['hint']['text'])
            self.assertEqual('Grounding hints' in p['prompt'],condition!='baseline')
            self.assertEqual(bool(p['failures']),condition=='rules_memory')
            for record in p['failures']:self.assertLess(record['last_turn'],155)
        self.assertEqual(hashes[0],self.boundary_hash)
        self.assertEqual(len(set(hashes)),3)

    def test_environment_and_failures_are_isolated(self):
        a=entry.Branch('rules_memory',1601,self.template)
        b=entry.Branch('rules_memory',1602,self.template)
        before=json.dumps(b.ledger.relevant(b.prepare(self.tokenizer,self.cfg)['observation']),sort_keys=True)
        prepared=a.prepare(self.tokenizer,self.cfg)
        decoded=dict(raw_output='',output_without_eos='Inspect. </think>Action: apply(3, 2)',
                     stopped_on_eos=True,stop_token_id=1,generation_truncated=False)
        with contextlib.redirect_stdout(io.StringIO()):
            e=a.commit(prepared,decoded,[1],0.)
        self.assertEqual(e['action_outcome'],'no_effect')
        self.assertEqual(a.episode.turn,156)
        self.assertEqual(b.episode.turn,155)
        self.assertEqual(before,json.dumps(b.ledger.relevant(b.prepare(self.tokenizer,self.cfg)['observation']),sort_keys=True))
        a.globals['bag'].tools.clear()
        self.assertGreater(len(b.globals['bag'].tools),0)
        a.globals['count'].key_steps=99
        self.assertEqual(b.globals['count'].key_steps,2)
        original=entry.base.runner.global_vars.count
        with self.assertRaises(RuntimeError):
            with a.activate():raise RuntimeError('restore')
        self.assertIs(entry.base.runner.global_vars.count,original)

    def test_location_hint_changes_only_hint_text(self):
        baseline=entry.Branch('baseline',1601,self.template)
        directed=entry.Branch('location_hint',1601,self.template)
        before=baseline.prepare(self.tokenizer,self.cfg)
        after=directed.prepare(self.tokenizer,self.cfg)
        self.assertEqual(after['hint']['text'],'Training hint: Go to cloakroom.')
        self.assertTrue(after['selected'].thinking)
        self.assertEqual(after['failures'],[])
        self.assertNotIn('Grounding hints',after['prompt'])
        self.assertNotIn('Observed failed attempts in this observed state:',after['prompt'])
        self.assertEqual(before['prompt'].replace(before['hint']['text'],after['hint']['text']),after['prompt'])
        self.assertEqual(baseline.episode.hints.remaining,directed.episode.hints.remaining)
        # 다음 표시 턴에도 목적지만 유지하며 Reasoning은 첫 노출에만 켜진다.
        directed.episode.hints.remaining-=1
        later=directed.prepare(self.tokenizer,self.cfg)
        self.assertFalse(later['selected'].thinking)
        self.assertEqual(later['hint']['text'],'Training hint: Go to cloakroom.')

    def test_numbered_fragment_hint_and_public_collection(self):
        location=entry.Branch('numbered_location',1601,self.template)
        find=entry.Branch('numbered_find',1601,self.template)
        a=location.prepare(self.tokenizer,self.cfg);b=find.prepare(self.tokenizer,self.cfg)
        self.assertEqual(b['hint']['text'],'Training hint: Go to cloakroom and find fragment 1.')
        self.assertEqual(a['prompt'].replace(a['hint']['text'],b['hint']['text']),b['prompt'])
        with find.activate(),contextlib.redirect_stdout(io.StringIO()):
            graph=find.episode.game
            graph.current_scene='cloakroom'
            observation=graph.describe()
            self.assertIn('there is fragment 1:',observation)
            self.assertNotIn('there is fragment:',observation)
            index=next(i for i,t in graph.action_cache.items() if t[:2]==('tool','fragment'))
            result=graph.react(f'click({index})')
            self.assertIn('collected a fragment 1.',result)
            self.assertIn('fragment',entry.base.runner.global_vars.bag.tools)
            observation=graph.describe()
            self.assertIn('fragment 1: a metal fragment',observation)
            self.assertIn('fragment 2:',observation)
            find.episode.memo.observe(observation,155)
            self.assertIn(('tool','fragment 1'),find.episode.memo.records)
        self.assertEqual(entry.fragment_one_label('applied fragment 2 to safe.'),'applied fragment 2 to safe.')

    def test_renamed_display_preserves_complete_reference_solution(self):
        with entry.base.scenario_context(entry.GAME) as escaped,contextlib.redirect_stdout(io.StringIO()):
            gv=entry.base.runner.global_vars;gv.reset_global_vars()
            graph=entry.FragmentOneGraph(str(entry.base.paths(entry.GAME)[0]),use_index=False)
            refs=entry.base.TrainingHints(entry.base.paths(entry.GAME)[1]).reference
            for row in refs:
                target=row['position'].split(' -> ')[-1]
                queue=collections.deque([(graph.current_scene,[])]);seen={graph.current_scene};route=None
                while queue:
                    current,chain=queue.popleft()
                    if current==target:route=chain;break
                    for dest in graph.scenes[current].scene_relations.values():
                        if dest not in seen and graph.scenes[dest].visible:
                            seen.add(dest);queue.append((dest,chain+[dest]))
                self.assertIsNotNone(route)
                for dest in route:
                    label=next(k for k,v in graph.scenes[graph.current_scene].scene_relations.items() if v==dest)
                    graph.describe();feedback=graph.react(f'move({label})')
                    self.assertNotIn('Error raised',feedback)
                graph.describe();feedback=graph.react(row['action_answer'])
                self.assertNotIn('Error raised',feedback)
                if row['action_answer']=='apply(fragment, safe)':
                    self.assertIn('applied fragment 1 to safe.',feedback)
            self.assertTrue(escaped(graph));self.assertEqual(gv.count.key_steps,22)

    def plan_step(self, branch, final, *, truncated=False):
        prepared=branch.prepare(self.tokenizer,self.cfg)
        output=('Consider the next step. </think>\n' if prepared['selected'].thinking else '')+final
        decoded=dict(raw_output=output,output_without_eos=output,
                     stopped_on_eos=not truncated,stop_token_id=1,generation_truncated=truncated)
        with contextlib.redirect_stdout(io.StringIO()):
            return branch.commit(prepared,decoded,[1],0.)

    def test_plan_passes_from_on_to_off_without_extra_game_turn(self):
        branch=entry.Branch('numbered_find_plan',1601,self.template)
        baseline=entry.Branch('numbered_find',1601,self.template)
        p=branch.prepare(self.tokenizer,self.cfg)
        before=baseline.prepare(self.tokenizer,self.cfg)
        self.assertEqual(p['hint'],before['hint'])
        self.assertEqual(p['observation'],before['observation'])
        self.assertNotIn('exactly one line',p['prompt'])
        self.assertNotIn('Grounding hints',p['prompt'])
        plan='Go to cloakroom and find fragment 1.'
        event=self.plan_step(branch,f'Plan: {plan}\nAction: move(4)')
        self.assertTrue(event['thinking'])
        self.assertEqual(event['scene_after'],'study room')
        self.assertEqual(event['action'],'move(4)')
        self.assertEqual(event['reasoning'],'Consider the next step.')
        self.assertEqual(branch.episode.turn,156)
        self.assertEqual(event['plan_after'],plan)
        p=branch.prepare(self.tokenizer,self.cfg)
        self.assertFalse(p['selected'].thinking)
        self.assertIn('Saved plan (your previous proposal):\n'+json.dumps(plan),p['prompt'])
        self.assertLessEqual(len(p['ids']),3840)
        self.assertIsNone(baseline.saved_plan)
        self.assertNotIn('Saved plan',baseline.prepare(self.tokenizer,self.cfg)['prompt'])
        # 행동 이력이 잘려도 별도 계획은 남는다.
        cfg=copy.copy(self.cfg);cfg.memory=0
        self.assertIn(plan,branch.prepare(self.tokenizer,cfg)['prompt'])
        changed=self.plan_step(branch,'Plan: Check the route to cloakroom.\nAction: memo()')
        self.assertFalse(changed['thinking'])
        self.assertEqual(changed['action_outcome'],'memo')
        self.assertEqual(changed['reward'],0)
        self.assertEqual(branch.episode.turn,157)
        self.assertEqual(branch.saved_plan,'Check the route to cloakroom.')
        self.assertEqual(changed['plan_before'],plan)

    def test_plan_errors_preserve_state_and_do_not_execute(self):
        cases=[('Action: move(4)',False),
               ('Plan: New\nAction: move(4)\nAction: click(1)',False),
               ('Plan: '+('x'*257)+'\nAction: move(4)',False),
               ('Plan:   \nAction: move(4)',False),
               ('Plan: New\nAction: move(4)',True),
               ('Plan: New\nAction: invalid(1)',False),
               ('Plan: New\nAction: input("broken, 1)',False)]
        for thinking in (True,False):
            for final,truncated in cases:
                with self.subTest(thinking=thinking,final=final[:50],truncated=truncated):
                    branch=entry.Branch('numbered_find_plan',1601,self.template)
                    branch.saved_plan='Keep the earlier goal.'
                    if not thinking:branch.episode.hints.remaining-=1
                    event=self.plan_step(branch,final,truncated=truncated)
                    self.assertTrue(event['parse_error'])
                    self.assertFalse(event['plan_accepted'])
                    self.assertIsNone(event['action'])
                    self.assertEqual(event['action_outcome'],'format_error')
                    self.assertEqual(event['scene_before'],event['scene_after'])
                    self.assertEqual(event['key_steps'],2)
                    self.assertEqual(branch.saved_plan,'Keep the earlier goal.')
                    self.assertIn('exactly two lines',event['feedback'])
                    self.assertEqual(branch.episode.turn,156)

    def test_plan_can_clear_and_survives_action_failure(self):
        branch=entry.Branch('numbered_find_plan',1601,self.template)
        event=self.plan_step(branch,'Plan: Try a tool before moving.\nAction: apply(3, 2)')
        self.assertEqual(event['action_outcome'],'no_effect')
        self.assertTrue(event['plan_accepted'])
        self.assertEqual(branch.saved_plan,'Try a tool before moving.')
        event=self.plan_step(branch,'Plan: NONE\nAction: memo()')
        self.assertIsNone(branch.saved_plan)
        self.assertTrue(event['plan_accepted'])

    def test_only_final_plan_is_saved_and_thinking_boundaries_are_required(self):
        branch=entry.Branch('numbered_find_plan',1601,self.template)
        prepared=branch.prepare(self.tokenizer,self.cfg)
        output='Plan: Ignore this\nAction: click(1)\n</think>\nPlan: Go to cloakroom.\nAction: move(4)'
        decoded=dict(raw_output=output,output_without_eos=output,
                     stopped_on_eos=True,stop_token_id=1,generation_truncated=False)
        with contextlib.redirect_stdout(io.StringIO()):
            event=branch.commit(prepared,decoded,[1],0.)
        self.assertEqual(branch.saved_plan,'Go to cloakroom.')
        self.assertEqual(event['scene_after'],'study room')
        self.assertEqual(event['raw_output'],output)
        for output,thinking in [('Plan: New\nAction: move(4)',True),
                                ('a</think>b</think>Plan: New\nAction: move(4)',True),
                                ('a</think>Plan: New\nAction: move(4)',False)]:
            self.assertIsNotNone(entry.plan_output(output,False,thinking)['error'])

    def test_failure_memory_uses_public_state_and_semantic_targets(self):
        ledger=entry.FailureLedger()
        observation="Scene Description:\nYou are in the scene 'room'.\nPossible Actions:\n<1> box\n\nTools in Bag:\n<1> fragment: curved"
        result=dict(action_outcome='no_effect',error_type=None,action='apply(1, 1)',
                    scene_before='room',action_targets=[dict(source='bag',name='fragment'),dict(source='scene',name='box')],
                    feedback='Wrong tool. Nothing happens.')
        ledger.observe(observation,result,1)
        renumbered=observation.replace('<1>','<7>')
        self.assertEqual(len(ledger.relevant(renumbered)),1)
        self.assertEqual(ledger.relevant(observation.replace('curved','straight')),[])
        result['action']='apply(7, 7)';ledger.observe(renumbered,result,2)
        self.assertEqual(ledger.relevant(renumbered)[0]['attempts'],2)
        result['action_outcome']='progress';ledger.observe(observation,result,3)
        self.assertEqual(ledger.relevant(observation)[0]['attempts'],2)

    def test_rng_rows_and_finished_rows_are_independent(self):
        a=entry.IndependentSampler([torch.Generator().manual_seed(11),torch.Generator().manual_seed(12)],.7,[0])
        b=entry.IndependentSampler([torch.Generator().manual_seed(12),torch.Generator().manual_seed(11)],.7,[0])
        scores=torch.tensor([[0.,1.,2.,3.],[1.,3.,2.,0.]])
        for _ in range(10):
            x=a(None,scores).argmax(-1);y=b(None,scores.flip(0)).argmax(-1)
            self.assertTrue(torch.equal(x,y.flip(0)))
        sampler=entry.IndependentSampler([torch.Generator().manual_seed(1)],.7,[0])
        sampler(None,torch.tensor([[0.,-float('inf')]]))
        state=sampler.generators[0].get_state().clone()
        self.assertEqual(sampler(None,torch.zeros(1,2)).argmax(-1).item(),0)
        self.assertTrue(torch.equal(state,sampler.generators[0].get_state()))

    def test_real_tiny_model_padding_and_sampling(self):
        torch.manual_seed(4)
        model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,pad_token_id=0,eos_token_id=31)).eval()
        model.requires_grad_(False)
        tokenizer=SimpleNamespace(pad_token_id=0,decode=lambda ids,**kw:' '.join(map(str,ids)))
        cfg=GenerationConfig(max_new_tokens=5,eos_token_id=[31],pad_token_id=0,do_sample=False)
        prepared=[dict(ids=ids,selected=SimpleNamespace(thinking=False,max_new_tokens=5),
                       branch=SimpleNamespace(generator=torch.Generator().manual_seed(seed)))
                  for ids,seed in [([1,3,4],11),([1,5],12)]]
        padded=entry.padded_inputs(prepared,0,'cpu')
        self.assertEqual(padded['input_ids'][1].tolist(),[0,1,5])
        self.assertEqual(padded['attention_mask'][1].tolist(),[0,1,1])
        together=entry.generate_batch(model,tokenizer,cfg,prepared,device='cpu',greedy=True)
        alone=[entry.generate_batch(model,tokenizer,cfg,[p],device='cpu',greedy=True)[0] for p in prepared]
        self.assertEqual([r[1] for r in together],[r[1] for r in alone])
        other=copy.deepcopy(prepared)
        together=entry.generate_batch(model,tokenizer,cfg,prepared,device='cpu')
        reversed_rows=entry.generate_batch(model,tokenizer,cfg,other[::-1],device='cpu')
        self.assertEqual([r[1] for r in together],[r[1] for r in reversed_rows][::-1])
        # 서로 다른 길이로 종료한 행에서 뒤쪽 padding을 잘라낸다.
        class Fake:
            def generate(self,**kwargs):
                return torch.cat([kwargs['input_ids'],torch.tensor([[7,31,0],[8,9,31]])],dim=1)
        result=entry.generate_batch(Fake(),tokenizer,cfg,prepared,device='cpu',greedy=True)
        self.assertEqual(result[0][1],[7,31]);self.assertEqual(result[1][1],[8,9,31])

    def test_on_only_plan_matches_a_on_then_preserves_plan_off(self):
        a=entry.Branch('numbered_find_plan',1601,self.template)
        b=entry.Branch('numbered_find_plan_on',1601,self.template)
        self.assertEqual(a.prepare(self.tokenizer,self.cfg)['prompt'],b.prepare(self.tokenizer,self.cfg)['prompt'])
        first=self.plan_step(b,'Plan: Go to cloakroom and find fragment 1.\nAction: move(4)')
        self.assertTrue(first['plan_update_allowed'])
        self.assertTrue(first['plan_accepted'])
        self.assertEqual(b.episode.turn,156)
        p=b.prepare(self.tokenizer,self.cfg)
        self.assertFalse(p['selected'].thinking)
        self.assertIn('exactly one line',p['prompt'])
        self.assertNotIn('exactly two lines',p['prompt'])
        self.assertIn('Go to cloakroom and find fragment 1.',p['prompt'])
        saved=b.saved_plan
        event=self.plan_step(b,'Action: move(2)')
        self.assertFalse(event['plan_update_allowed'])
        self.assertFalse(event['plan_accepted'])
        self.assertIsNone(event['proposed_plan'])
        self.assertEqual(event['action'],'move(2)')
        self.assertEqual(b.saved_plan,saved)
        event=self.plan_step(b,'Action: memo()')
        self.assertEqual(event['action_outcome'],'memo')
        self.assertEqual(event['reward'],0)
        self.assertEqual(b.saved_plan,saved)
        cfg=copy.copy(self.cfg);cfg.memory=0
        self.assertIn(saved,b.prepare(self.tokenizer,cfg)['prompt'])

    def test_on_only_off_cannot_replace_clear_or_execute_extra_plan(self):
        for final,truncated in [('Plan: NONE\nAction: move(4)',False),
                                ('Plan: Different goal\nAction: move(4)',False),
                                ('Action: move(4)',True),('Action: invalid(1)',False)]:
            with self.subTest(final=final,truncated=truncated):
                b=entry.Branch('numbered_find_plan_on',1601,self.template)
                b.saved_plan='Keep this goal.';b.episode.hints.remaining-=1
                event=self.plan_step(b,final,truncated=truncated)
                self.assertTrue(event['parse_error'])
                self.assertIsNone(event['action'])
                self.assertEqual(event['scene_before'],event['scene_after'])
                self.assertEqual(b.saved_plan,'Keep this goal.')
                self.assertFalse(event['plan_update_allowed'])
                self.assertFalse(event['plan_accepted'])
        # 아직 계획이 없거나 행동이 실제 진척을 만들어도 OFF에서는 새 계획을 만들지 않는다.
        b=entry.Branch('numbered_find_plan_on',1601,self.template)
        b.episode.hints.remaining-=1
        with b.activate():b.episode.game.current_scene='cloakroom'
        p=b.prepare(self.tokenizer,self.cfg)
        with b.activate():
            index=next(i for i,t in b.episode.game.action_cache.items() if t[:2]==('tool','fragment'))
        event=self.plan_step(b,f'Action: click({index})')
        self.assertEqual(event['action_outcome'],'progress')
        self.assertIsNone(b.saved_plan)
        self.assertFalse(event['plan_update_allowed'])

    def test_on_only_reissued_hint_updates_plan_and_mode_feedback_is_consistent(self):
        b=entry.Branch('numbered_find_plan_on',1601,self.template)
        b.saved_plan='Earlier goal.'
        event=self.plan_step(b,'Action: move(4)')
        self.assertEqual(event['parse_error'],'invalid_plan_format')
        self.assertEqual(b.saved_plan,'Earlier goal.')
        off=b.prepare(self.tokenizer,self.cfg)
        self.assertFalse(off['selected'].thinking)
        self.assertNotIn('exactly two lines',off['prompt'])
        self.plan_step(b,'Plan: Unexpected\nAction: move(4)')
        b.episode.hints.remaining=b.episode.hints.window_turns
        on=b.prepare(self.tokenizer,self.cfg)
        self.assertTrue(on['selected'].thinking)
        self.assertNotIn('exactly one line',on['prompt'])
        updated=self.plan_step(b,'Plan: New goal.\nAction: memo()')
        self.assertTrue(updated['plan_accepted'])
        self.assertEqual(b.saved_plan,'New goal.')
        b.episode.hints.remaining=b.episode.hints.window_turns
        cleared=self.plan_step(b,'Plan: NONE\nAction: memo()')
        self.assertTrue(cleared['plan_update_allowed'])
        self.assertIsNone(b.saved_plan)

    def test_a_first64_actual_log_replay_is_unchanged_and_b_initial_on_matches(self):
        from pathlib import Path
        path=Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/batch_hint_probe/20261128_225308_269ac3df/events.jsonl')
        branches={seed:entry.Branch('numbered_find_plan',seed,self.template) for seed in (1601,1602,1603,1604)}
        checked=0
        with path.open() as stream,contextlib.redirect_stdout(io.StringIO()):
            for line in stream:
                old=json.loads(line)
                if old['event']!='step' or old['turn']>=219:continue
                a=branches[old['seed']];p=a.prepare(self.tokenizer,self.cfg)
                self.assertEqual(entry.hashlib.sha256(p['prompt'].encode()).hexdigest(),old['prompt_sha256'])
                if old['turn']==155:
                    b=entry.Branch('numbered_find_plan_on',old['seed'],self.template)
                    self.assertEqual(b.prepare(self.tokenizer,self.cfg)['ids'],old['input_token_ids'])
                decoded={k:old[k] for k in ('raw_output','output_without_eos','stopped_on_eos','stop_token_id','generation_truncated')}
                new=a.commit(p,decoded,old['response_token_ids'],0.)
                for key in ('action','feedback','scene_after','key_steps','plan_after','parse_error','reward'):
                    self.assertEqual(new[key],old[key],(old['seed'],old['turn'],key))
                checked+=1
        self.assertEqual(checked,256)

    def test_generation_deadline_aborts_without_environment_commit(self):
        model=LlamaForCausalLM(LlamaConfig(vocab_size=32,hidden_size=16,intermediate_size=32,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,pad_token_id=0,eos_token_id=31)).eval()
        tokenizer=SimpleNamespace(pad_token_id=0,decode=lambda ids,**kw:' '.join(map(str,ids)))
        cfg=GenerationConfig(max_new_tokens=5,eos_token_id=[31],pad_token_id=0,do_sample=False)
        branch=entry.Branch('numbered_find_plan',1601,self.template)
        branch.saved_plan='Go to cloakroom.'
        prepared=[dict(ids=[1,3,4],selected=SimpleNamespace(thinking=False,max_new_tokens=5),branch=branch)]
        ticks=iter([0.,2.])
        with patch.object(entry.time,'monotonic',side_effect=lambda:next(ticks,2.)):
            with self.assertRaises(entry.GenerationDeadline):
                entry.generate_batch(model,tokenizer,cfg,prepared,device='cpu',greedy=True,deadline=1.)
        self.assertEqual(branch.episode.turn,155)
        self.assertEqual(branch.saved_plan,'Go to cloakroom.')
        self.assertEqual(branch.steps,[])
        self.assertFalse(entry.WallDeadline(None)(None,None))
        with patch.object(entry.time,'monotonic',return_value=3.):
            with self.assertRaises(entry.GenerationDeadline):entry.WallDeadline(1.).check()

    def test_distribution_gate_accepts_roundoff_but_rejects_large_changes(self):
        prepared=[dict(ids=[1,2])]
        batch=SimpleNamespace(sequences=torch.tensor([[1,2,0]]),scores=[torch.tensor([[1.,1.001,0.]])])
        near=SimpleNamespace(sequences=torch.tensor([[1,2,1]]),scores=[torch.tensor([[1.001,1.,0.]])])
        metrics=entry.compare_greedy_scores(batch,[near],2,prepared,[9])
        self.assertTrue(metrics[0]['passed']);self.assertFalse(metrics[0]['exact_tokens'])
        far=SimpleNamespace(sequences=torch.tensor([[1,2,1]]),scores=[torch.tensor([[-5.,5.,0.]])])
        self.assertFalse(entry.compare_greedy_scores(batch,[far],2,prepared,[9])[0]['passed'])


if __name__=='__main__':unittest.main()
