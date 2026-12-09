"""세 실제 환경의 상태 격리, A 공식 풀이, 배치 스케줄과 실패 복구를 검사한다."""
import collections
import contextlib
import copy
import io
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
import play_escape_qwen35_9b_batch_scenarios as entry
from escape_training_hints import split_action


class BatchScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg=entry.base.settings(2048,0)
        cls.tokenizer=entry.base.AutoTokenizer.from_pretrained(entry.base.goal.verified_snapshot(),local_files_only=True)

    def branches(self, seeds=(1601,)):
        with contextlib.redirect_stdout(io.StringIO()):
            return entry.make_branches(entry.GAMES,seeds,self.cfg)

    def play(self, branch, command):
        p=branch.prepare(self.tokenizer,self.cfg)
        with branch.activate():
            action=command(branch.episode.game) if callable(command) else command
        output=('Review current clues.</think>\n' if p['selected'].thinking else '')+'Plan: Follow the current clues.\nAction: '+action
        decoded=dict(raw_output=output,output_without_eos=output,stopped_on_eos=True,stop_token_id=1,generation_truncated=False)
        events=[]
        with contextlib.redirect_stdout(io.StringIO()):
            result=branch.commit(p,decoded,[1],0.,lambda event,**fields:events.append(dict(event=event,**fields)))
        self.assertEqual(events[0]['game'],branch.game_name)
        return result

    def test_fresh_start_all_modes_and_nested_context_isolation(self):
        gv=entry.base.runner.global_vars
        original={key:getattr(gv,key) for key in entry.GLOBAL_NAMES}
        branches=self.branches((1601,1602))
        self.assertEqual(len({b.id for b in branches}),6)
        self.assertEqual(len({b.generator_seed for b in branches}),6)
        self.assertTrue(all(b.episode.turn==0 and b.saved_plan is None for b in branches))
        for key,value in original.items():self.assertIs(getattr(gv,key),value)
        for b in branches:
            self.assertEqual(b.episode.hints.reference,entry.base.TrainingHints(entry.base.paths(b.game_name)[1]).reference)
            self.assertEqual(isinstance(b.episode.game,entry.batch.FragmentOneGraph),b.game_name=='game2-1-easy')
        for thinking in (False,True):
            prepared=entry.smoke_inputs(branches,self.tokenizer,self.cfg,thinking)
            self.assertEqual(len(prepared),3)
            self.assertTrue(all(p['selected'].thinking==thinking for p in prepared))
            self.assertTrue(all(len(p['ids'])<=3840 for p in prepared))
            self.assertTrue(all('exactly two lines' in p['prompt'] for p in prepared))
        a,b=branches[:2]
        with a.activate():
            outer=gv.count
            self.assertFalse(entry.base.runner.actual_escape(a.episode.game))
            with self.assertRaises(RuntimeError):
                with b.activate():
                    self.assertIs(gv.count,b.globals['count'])
                    raise RuntimeError('restore')
            self.assertIs(gv.count,outer)
            self.assertFalse(entry.base.runner.actual_escape(a.episode.game))
        a.globals['count'].key_steps=99
        self.assertTrue(all(b.globals['count'].key_steps==0 for b in branches[1:]))
        a.saved_plan='Only branch A';a.episode.hints.remaining=7
        self.assertTrue(all(b.saved_plan is None and b.episode.hints.remaining==0 for b in branches[1:]))

    def test_interleaved_round_mixed_modes_and_terminal_exclusion(self):
        branches=self.branches()
        branches[1].episode.hints.active=dict(reference_index=0,text='fixture',kind='fixture')
        branches[1].episode.hints.remaining=10
        groups=entry.prepare_round(branches,self.tokenizer,self.cfg,2)
        self.assertEqual([len(groups[False]),len(groups[True])],[2,1])
        for rows in groups.values():
            self.assertEqual([len(p['ids']) for p in rows],sorted(len(p['ids']) for p in rows))
        for b in reversed(branches):
            event=self.play(b,'memo()')
            self.assertIsNone(event['parse_error'])
            self.assertEqual(event['reward'],0)
        self.assertEqual([b.episode.turn for b in branches],[1,1,1])
        branches[0].steps[-1]['actual_escape']=True
        groups=entry.prepare_round(branches,self.tokenizer,self.cfg,2)
        self.assertEqual(sum(map(len,groups.values())),2)
        groups=entry.prepare_round(branches,self.tokenizer,self.cfg,1)
        self.assertEqual(sum(map(len,groups.values())),0)

    def test_three_reference_solutions_through_indexed_plan_action_commit(self):
        branches=self.branches()
        for b in branches:
            with self.subTest(game=b.game_name):
                references=b.episode.hints.reference
                for row in references:
                    graph=b.episode.game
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
                        def move(g,dest=dest):
                            index=next(i for i,value in g.action_cache.items() if value[0]=='scene' and value[-1]==dest)
                            return f'move({index})'
                        event=self.play(b,move)
                        self.assertIsNone(event['parse_error']);self.assertFalse(event['target_errors'])
                    verb,args=split_action(row['action_answer'])
                    def command(g,verb=verb,args=args):
                        converted=[]
                        for i,arg in enumerate(args):
                            if verb=='input' and i==0:converted.append(arg);continue
                            bag=verb=='craft' or (verb=='apply' and i==0)
                            cache=entry.base.runner.global_vars.bag.action_cache if bag else g.action_cache
                            converted.append(str(next(j for j,value in cache.items() if value[0]!='scene' and value[1].lower()==arg.lower())))
                        return verb+'('+', '.join(converted)+')'
                    try:
                        event=self.play(b,command)
                    except IndexError as error:
                        invalid=[(name,key,obj.current_state,len(obj.states),obj.visible,getattr(obj,'interactable',None))
                                 for name,scene in graph.scenes.items()
                                 for key,wrap in scene.items.items() for obj in [wrap['item']]
                                 if not 0<=obj.current_state<len(obj.states)]
                        raise AssertionError((row,invalid)) from error
                    self.assertIsNone(event['parse_error'],row)
                    self.assertFalse(event['target_errors'],row)
                self.assertTrue(event['actual_escape'])
                self.assertEqual(event['key_steps'],entry.base.SCENARIOS[b.game_name][3])
                self.assertEqual(b.result(2048,'completed')['status'],'escaped')
                self.assertTrue(b.finished(2048))
                self.assertEqual(len(b.steps),b.episode.turn)

    def test_hint_after_50_stuck_turns_and_plan_carry_for_every_game(self):
        branches=self.branches()
        for b in branches:
            for _ in range(50):self.play(b,'memo()')
            p=b.prepare(self.tokenizer,self.cfg)
            self.assertTrue(p['selected'].thinking,b.game_name)
            target=b.episode.hints.reference[p['hint']['reference_index']]['position'].split(' -> ')[-1]
            self.assertIn('Go to '+target,p['hint']['text'])
            self.assertIn('Follow the current clues.',p['prompt'])
            event=self.play(b,'memo()')
            self.assertTrue(event['thinking'])
            self.assertFalse(b.prepare(self.tokenizer,self.cfg)['selected'].thinking)

    def test_oom_and_deadline_restore_each_rng_before_retry(self):
        branches=self.branches()
        prepared=[]
        for b in branches:
            b.generator=torch.Generator().manual_seed(b.generator_seed)
            prepared.append(dict(branch=b))
        initial=[b.generator.get_state().clone() for b in branches]
        def fail(*args,**kwargs):
            for b in branches:torch.rand(3,generator=b.generator)
            raise torch.cuda.OutOfMemoryError('fixture')
        with patch.object(entry.batch,'generate_batch',side_effect=fail):
            self.assertIsNone(entry.try_generate(None,None,None,prepared,1.,device='cpu'))
        for b,state in zip(branches,initial):self.assertTrue(torch.equal(b.generator.get_state(),state))
        def deadline(*args,**kwargs):
            fail_states=[torch.rand(1,generator=b.generator) for b in branches]
            raise entry.batch.GenerationDeadline('fixture')
        with patch.object(entry.batch,'generate_batch',side_effect=deadline):
            with self.assertRaises(entry.batch.GenerationDeadline):entry.try_generate(None,None,None,prepared,1.,device='cpu')
        for b,state in zip(branches,initial):self.assertTrue(torch.equal(b.generator.get_state(),state))
        self.assertTrue(all(b.episode.turn==0 for b in branches))

    def test_removed_item_signature_preserves_valid_hashes_and_restores_aliases(self):
        original=entry.loop_reward.world_signature
        for b in self.branches():
            with b.activate():
                self.assertEqual(original(b.episode.game),entry.completed_item_signature(b.episode.game))
        self.assertIs(entry.loop_reward.world_signature,original)
        with self.assertRaises(RuntimeError):
            with entry.completed_item_tracking():raise RuntimeError('restore')
        self.assertIs(entry.loop_reward.world_signature,original)
        b=self.branches()[0]
        item=next(iter(b.episode.game.scenes[b.episode.game.current_scene].items.values()))['item']
        item.current_state=len(item.states);item.visible=False;item.interactable=False
        with b.activate():
            self.assertIsInstance(entry.completed_item_signature(b.episode.game),str)
            item.interactable=True
            with self.assertRaises(ValueError):entry.completed_item_signature(b.episode.game)

    def test_batch_sizing_uses_live_memory_and_separate_mode_caps(self):
        sizing=entry.BatchSizing(12,.82)
        stats=dict(device_used_bytes=90,reserved_bytes=90,peak_allocated_bytes=50,total_bytes=100)
        fraction=sizing.observe(False,4,stats)
        self.assertEqual(fraction,.5)
        self.assertEqual(sizing.caps,{False:6,True:2})
        sizing.oom(False,6)
        self.assertEqual(sizing.caps[False],3)
        stats['peak_allocated_bytes']=90
        sizing.observe(True,2,stats)
        self.assertEqual(sizing.caps[True],1)
        with self.assertRaises(RuntimeError):sizing.oom(True,1)

    def test_summary_distinguishes_time_censoring_and_turn_limit(self):
        branches=self.branches()
        self.play(branches[0],'memo()')
        args=SimpleNamespace(turns=1,games=list(entry.GAMES))
        report=entry.summary(branches,args,'soft_time_limit',10.,12,2.)
        self.assertEqual([r['status'] for r in report['evaluations']],['turn_limit','censored_time','censored_time'])
        self.assertEqual(report['total_environment_turns'],1)
        self.assertEqual(report['generation_tokens_per_second'],6.)
        self.assertEqual(sum(r['censored'] for r in report['counts_by_game'].values()),2)
        self.assertEqual(report['training_updates'],0)


if __name__=='__main__':unittest.main()
