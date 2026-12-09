"""지침 외 입력/환경 동일성, 짝지은 RNG, 조건 격리와 관찰 기반 계측을 검사한다."""
import contextlib
import io
import unittest
import torch
import play_escape_exploration_icl as e

class ExplorationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg=e.engine.base.settings(128,0)
        cls.tok=e.engine.base.AutoTokenizer.from_pretrained(e.engine.base.goal.verified_snapshot(),local_files_only=True)

    def branches(self):
        with contextlib.redirect_stdout(io.StringIO()):return e.make_branches(e.TRAIN_GAMES,[4101],self.cfg)

    def play(self,b,output):
        p=b.prepare(self.tok,self.cfg)
        d=dict(raw_output=output,output_without_eos=output,stopped_on_eos=True,stop_token_id=1,generation_truncated=False)
        events=[]
        with contextlib.redirect_stdout(io.StringIO()):r=b.commit(p,d,[1],0,lambda event,**fields:events.append(fields))
        self.assertEqual(events[0]['experiment_condition'],b.arm)
        return r

    def test_control_exact_and_treatment_only_adds_rules(self):
        for on in (False,True):
            control=e.instruction('control',on)
            self.assertEqual(control,e.BASE_PLAN(on))
            self.assertEqual(e.instruction('exploration',on).replace(e.RULES,''),control)
        bs=self.branches()
        for a,b in zip(bs[::2],bs[1::2]):
            self.assertEqual(a.generator_seed,b.generator_seed)
            self.assertNotEqual(a.id,b.id)
            p=a.prepare(self.tok,self.cfg);q=b.prepare(self.tok,self.cfg)
            self.assertEqual(p['observation'],q['observation'])
            self.assertEqual(q['prompt'].replace(e.RULES,''),p['prompt'])
            self.assertIs(e.engine.batch.plan_instruction,e.BASE_PLAN)

    def test_arms_isolated_in_nested_contexts_and_plan_feedback(self):
        a,b=self.branches()[:2]
        with b.activate():
            self.assertIn(e.RULES,e.engine.batch.plan_instruction(False))
            with a.activate():self.assertNotIn(e.RULES,e.engine.batch.plan_instruction(False))
            self.assertIn(e.RULES,e.engine.batch.plan_instruction(False))
        self.assertIs(e.engine.batch.plan_instruction,e.BASE_PLAN)
        r=self.play(b,'Plan: Inspect a listed passage.\nAction: move(4)')
        self.assertEqual(r['scene_after'],'dining room and kitchen')
        self.assertEqual(a.episode.turn,0);self.assertIsNone(a.saved_plan)
        self.assertEqual(b.episode.turn,1)

    def test_collection_delay_uses_observed_scene(self):
        a=self.branches()[0]
        self.play(a,'Plan: Inspect the kitchen.\nAction: move(4)')
        self.play(a,'Plan: Inspect the table.\nAction: move(2)')
        self.play(a,'Plan: Collect the visible shard.\nAction: click(1)')
        self.assertEqual(a.collection_delays,[dict(tool='shard_1',first_visible=2,collected_turn=2,delay=0)])
        self.assertEqual(len(a.observed_scenes),3)

    def test_both_conditions_checked_in_both_thinking_modes(self):
        bs=self.branches()
        for on in (False,True):
            ps=e.smoke_inputs(bs,self.tok,self.cfg,on)
            self.assertEqual(len(ps),4)
            self.assertTrue(all(p['selected'].thinking==on for p in ps))
            self.assertTrue(all(len(p['ids'])<=3840 for p in ps))
        self.assertTrue(all(b.episode.turn==0 for b in bs))

    def test_test_game_rejected_and_patches_restored(self):
        with self.assertRaises(ValueError):e.make_branches(['game3-2-easy'],[4101],self.cfg)
        before=e.engine.make_branches
        with self.assertRaises(RuntimeError):
            with e.installed():
                self.assertIs(e.engine.make_branches,e.make_branches)
                raise RuntimeError('fixture')
        self.assertIs(e.engine.make_branches,before)

if __name__=='__main__':unittest.main()
