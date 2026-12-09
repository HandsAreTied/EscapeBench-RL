"""새 보상 checkpoint의 부분 수집/ready 경계, 재개 업데이트 및 동결평가 라우팅."""
from contextlib import redirect_stdout
from dataclasses import asdict
import copy
import io
import json
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn
from test_escape_ppo_qwen35_9b import tiny_model
import manage_escape_ppo_potential as app

p, potential = app.ppo, app.potential


class LifecycleTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer=app.base.AutoTokenizer.from_pretrained(app.base.goal.verified_snapshot(),local_files_only=True)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.args=potential.parse_args(['--check','--rounds','1','--updates','2','--train_seeds','2701'])
        self.cfg=app.base.settings(self.args.episode_turns,0)
        torch.manual_seed(17)
        self.model,_=app.original.lora.attach_lora(tiny_model(),2)
        self.model.eval();self.head=nn.Linear(32,1)
        self.optimizer=torch.optim.AdamW([
            dict(params=[x for x in self.model.parameters() if x.requires_grad],lr=1e-3),
            dict(params=self.head.parameters(),lr=1e-3)],eps=1e-5,weight_decay=0.)
        with potential.isolated_protocol(self.args),redirect_stdout(io.StringIO()):
            self.branches=app.entry.make_branches(p.TRAIN_GAMES,[2701],self.cfg)
        self.samples=[]
        for i,b in enumerate(self.branches):
            b.generator=torch.Generator().manual_seed(b.generator_seed)
            prepared=b.prepare(self.tokenizer,self.cfg)
            text='Plan: Review observed clues.\nAction: memo()'
            decoded=dict(raw_output=text,output_without_eos=text,stopped_on_eos=True,stop_token_id=0,generation_truncated=False)
            event=b.commit(prepared,decoded,[1],0.,lambda *a,**kw:None)
            ids=torch.tensor([[1,2,3,4+i,5,6]])
            with torch.no_grad(),potential.isolated_protocol(self.args):
                old,value=p.policy_stats(self.model,self.head,ids,3)
                with self.model.disable_adapter():ref,_=p.policy_stats(self.model,self.head,ids,3,with_value=False)
            self.samples.append(dict(game=b.game_name,branch_id=b.id,episode_id=0,turn=0,
                input_ids=ids,old_log_probs=old,ref_log_probs=ref,old_value=float(value),
                reward=event['reward'],reward_components=event['reward_components'],
                terminal=False,truncated=False,policy_version=0,thinking=False))
        baseline=json.loads((app.original.BASELINE/'manifest.json').read_text())
        self.manifest=dict(training_protocol=potential.PROTOCOL,train_games=list(p.TRAIN_GAMES),
            model=app.base.goal.MODEL_ID,revision=app.base.goal.REVISION,training_updates=0,adapter_loaded=True,
            source_sha256={},settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(self.args).items()},
            agent_settings=vars(self.cfg),reward_config=asdict(potential.reward_config(self.args)),
            instruction_by_mode=baseline['instruction_by_mode'],baseline_run=str(app.original.BASELINE))

    def save(self,phase='collect',samples=None,manifest=None):
        if samples is None:samples=self.samples[:1] if phase=='collect' else self.samples
        with redirect_stdout(io.StringIO()):fps=app.original.fingerprints(self.branches,self.tokenizer,self.cfg)
        self.runtime=dict(update=0,total_turns=len(samples),samples=samples,phase=phase,fingerprints=fps)
        with potential.isolated_protocol(self.args):
            return p.save_training(self.root,self.model,self.head,self.optimizer,self.branches,
                                   manifest or self.manifest,self.runtime)

    def test_partial_checkpoint_preserves_next_prompt_plan_reward_and_rng(self):
        path=self.save();expected=[torch.rand(4,generator=b.generator) for b in self.branches]
        _,_,env,state=app.read_checkpoint(path)
        app.verify_fingerprints(env,self.tokenizer,self.cfg)
        restored=p.restore_training(path,self.model,self.head,self.optimizer,env,state,'cpu')
        self.assertEqual(len(env['runtime']['samples']),1)
        for b,want in zip(restored,expected):
            torch.testing.assert_close(torch.rand(4,generator=b.generator),want)
            self.assertIsInstance(b,potential.PotentialBranch)
            self.assertAlmostEqual(b.episode.total_reward,-.001)
            self.assertEqual(b.saved_plan,'Review observed clues.')

    def test_ready_checkpoint_next_update_matches_uninterrupted(self):
        # 실제 optimizer state를 먼저 만든 뒤 저장한다.
        samples=copy.deepcopy(self.samples)
        with potential.isolated_protocol(self.args):
            p.advantages(samples,{b.id:.1 for b in self.branches},self.args)
            p.update_policy(self.model,self.head,self.optimizer,samples,self.args,lambda *a,**kw:None,0)
        path=self.save('ready')
        _,_,env,state=app.read_checkpoint(path)
        self.assertTrue(state['optimizer']['state'])
        def update(samples):
            with potential.isolated_protocol(self.args):
                p.advantages(samples,{b.id:.1 for b in self.branches},self.args)
                return p.update_policy(self.model,self.head,self.optimizer,samples,self.args,lambda *a,**kw:None,0)
        p.restore_training(path,self.model,self.head,self.optimizer,env,state,'cpu')
        update(copy.deepcopy(env['runtime']['samples']))
        expected={k:v.detach().clone() for k,v in self.model.named_parameters() if v.requires_grad}
        expected_head=copy.deepcopy(self.head.state_dict())
        _,_,env,state=app.read_checkpoint(path)
        p.restore_training(path,self.model,self.head,self.optimizer,env,state,'cpu')
        update(copy.deepcopy(env['runtime']['samples']))
        for k,v in self.model.named_parameters():
            if k in expected:torch.testing.assert_close(v,expected[k],rtol=0,atol=0)
        for k,v in self.head.state_dict().items():torch.testing.assert_close(v,expected_head[k],rtol=0,atol=0)

    def test_changed_reward_wrong_policy_and_corruption_rejected(self):
        bad=copy.deepcopy(self.manifest);bad['reward_config']['step_cost']=.5
        with self.assertRaisesRegex(ValueError,'보상'):app.read_checkpoint(self.save(manifest=bad))
        badsamples=copy.deepcopy(self.samples);badsamples[0]['policy_version']=7
        with self.assertRaisesRegex(ValueError,'정책'):app.read_checkpoint(self.save(samples=badsamples))
        path=self.save();f=path/'training.pt';f.write_bytes(f.read_bytes()+b'corruption')
        with self.assertRaisesRegex(ValueError,'손상'):app.read_checkpoint(path)

    def test_source_mismatch_and_test_environment_rejected(self):
        bad=copy.deepcopy(self.manifest);bad['source_sha256']={'src/manage_escape_ppo_potential.py':'wrong'}
        with self.assertRaisesRegex(ValueError,'소스 불일치'):app.read_checkpoint(self.save(manifest=bad))
        bad=copy.deepcopy(self.manifest);bad['train_games']=['game1-1-easy','game3-2-easy']
        with self.assertRaises(ValueError):app.read_checkpoint(self.save(manifest=bad))

    def test_remaining_budget_does_not_restart_or_extend_original_target(self):
        cli=SimpleNamespace(check=True,soft_minutes=50,hard_minutes=55,log_dir=self.root)
        args,target=app.resume_args(self.manifest,dict(update=1),cli)
        self.assertEqual((args.updates,target),(1,2))
        with self.assertRaisesRegex(ValueError,'완료'):app.resume_args(self.manifest,dict(update=2),cli)
        second=dict(self.manifest,planned_total_updates=64)
        second['settings']=dict(self.manifest['settings'],updates=54)
        self.assertEqual(app.resume_args(second,dict(update=20),cli)[0].updates,44)

    def test_eval_uses_baseline_branch_and_fixed_defaults_without_training_patch(self):
        path=self.save();old=app.entry.ScenarioBranch;oldprotocol=p.PROTOCOL
        def fake(argv):
            self.assertIs(app.entry.ScenarioBranch,old)
            self.assertEqual(p.PROTOCOL,potential.PROTOCOL)
            self.assertIn('game3-2-easy',argv)
            self.assertIn('1604',argv)
            self.assertIn('2048',argv)
        with patch.object(app.frozen,'main',side_effect=fake) as run:
            app.eval_main(['--checkpoint',str(path),'--check']);run.assert_called_once()
        self.assertEqual(p.PROTOCOL,oldprotocol)

    def test_both_cpu_preflights_complete_without_loading_model(self):
        path=self.save()
        with patch.object(potential,'load_model',side_effect=AssertionError('GPU load forbidden')),redirect_stdout(io.StringIO()):
            app.resume_main(['--checkpoint',str(path),'--check','--log_dir',str(self.root/'resume')])
            app.eval_main(['--checkpoint',str(path),'--check','--log_dir',str(self.root/'eval')])
        resume=json.loads(next((self.root/'resume').glob('*/preflight.json')).read_text())
        self.assertTrue(resume['fingerprints_match'])
        manifest=json.loads(next((self.root/'eval').glob('*/manifest.json')).read_text())
        self.assertEqual((len(manifest['games']),len(manifest['seeds']),manifest['training_updates']),(3,4,0))
        baseline=json.loads((app.original.BASELINE/'manifest.json').read_text())
        self.assertEqual(manifest['settings'],baseline['settings'])
