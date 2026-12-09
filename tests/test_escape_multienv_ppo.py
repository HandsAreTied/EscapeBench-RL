"""행동 GAE/동일가중 PPO/원본보존/부분 수집 및 optimizer 재개를 CPU 검사한다."""
import contextlib
import copy
import io
import tempfile
from pathlib import Path
from types import SimpleNamespace
import unittest

import torch
from torch import nn
from test_escape_ppo_qwen35_9b import tiny_model
import train_escape_ppo_qwen35 as lora
import train_escape_ppo_qwen35_9b_multienv as app
import escape_multienv_ppo as p


class MultiEnvTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2);torch.manual_seed(3)
        self.args=app.parse_args(['--check','--smoke'])
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup);self.root=Path(self.tmp.name)

    def sample(self,branch='a',reward=1.,value=0.,terminal=False,truncated=False,turn=0,episode=0):
        return dict(game=p.TRAIN_GAMES[0],branch_id=branch,reward=reward,old_value=value,
                    old_log_probs=torch.zeros(2),ref_log_probs=torch.zeros(2),terminal=terminal,
                    truncated=truncated,turn=turn,episode_id=episode)

    def test_turn_gae_isolates_branches_terminal_and_timeout(self):
        self.args.gamma=1.;self.args.gae_lambda=1.
        a=self.sample(reward=1,turn=0);b=self.sample('b',reward=100,terminal=True)
        c=self.sample(reward=2,terminal=True,turn=1)
        p.advantages([a,b,c],{'a':0.,'b':0.},self.args)
        self.assertEqual([s['return'] for s in [a,b,c]],[3.,100.,2.])
        a=self.sample(reward=1,truncated=True);a['timeout_value']=5.
        b=self.sample(reward=100,terminal=True,episode=1)
        p.advantages([a,b],{'a':0.},self.args)
        self.assertEqual(a['return'],6.)
        c=self.sample(reward=2);p.advantages([c],{'a':4.},self.args);self.assertEqual(c['return'],6.)

    def test_test_environment_and_eval_seeds_cannot_enter_training(self):
        with self.assertRaises(ValueError):p.validate_games(['game1-1-easy','game3-2-easy'])
        s=self.sample();s['game']='game3-2-easy'
        with self.assertRaises(ValueError):p.advantages([s],{'a':0.},self.args)
        with contextlib.redirect_stderr(io.StringIO()),self.assertRaises(SystemExit):app.parse_args(['--check','--train_seeds','1601'])

    def test_action_weight_does_not_scale_with_reasoning_length(self):
        values=[]
        for length in [2,200]:
            logp=torch.full((length,),.1,requires_grad=True);v=torch.tensor(.1,requires_grad=True)
            s=dict(old_log_probs=torch.zeros(length),old_value=0.,advantage=2.,**{'return':.3})
            loss,_=p.loss_for_turn(logp,v,s,self.args);loss.backward()
            values.append((float(loss),float(logp.grad.sum()),float(v.grad)))
        torch.testing.assert_close(torch.tensor(values[0]),torch.tensor(values[1]))

    def model(self):
        model,_=lora.attach_lora(tiny_model(),2);model.eval()
        head=nn.Linear(32,1);nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        optimizer=torch.optim.AdamW([x for x in model.parameters() if x.requires_grad]+list(head.parameters()),lr=1e-3)
        return model,head,optimizer

    def samples(self,model,head):
        result=[]
        for i in range(2):
            ids=torch.tensor([[1,2,3,4+i,5,6]])
            with torch.no_grad():
                old,v=p.policy_stats(model,head,ids,3)
                with model.disable_adapter():ref,_=p.policy_stats(model,head,ids,3,with_value=False)
            s=self.sample(str(i),reward=i+.5,terminal=True);s.update(input_ids=ids,old_log_probs=old,ref_log_probs=ref,old_value=float(v))
            result.append(s)
        p.advantages(result,{'0':0.,'1':0.},self.args)
        return result

    def test_real_optimizer_changes_lora_and_critic_not_frozen_reference(self):
        model,head,optimizer=self.model();samples=self.samples(model,head)
        frozen={n:x.detach().clone() for n,x in model.named_parameters() if not x.requires_grad}
        stats=p.update_policy(model,head,optimizer,samples,self.args,lambda *a,**kw:None,0)
        self.assertGreater(stats['adapter_delta_l2'],0);self.assertGreater(stats['optimizer_steps'],0)
        self.assertGreater(float(head.weight.abs().sum()),0)
        for n,x in model.named_parameters():
            if n in frozen:torch.testing.assert_close(x,frozen[n],rtol=0,atol=0)
        with torch.no_grad(),model.disable_adapter():ref,_=p.policy_stats(model,head,samples[0]['input_ids'],3,with_value=False)
        torch.testing.assert_close(ref,samples[0]['ref_log_probs'])

    def test_checkpoint_restores_optimizer_partial_rollout_and_next_rng(self):
        model,head,optimizer=self.model();samples=self.samples(model,head)
        p.update_policy(model,head,optimizer,samples,self.args,lambda *a,**kw:None,0)
        cfg=p.entry.base.settings(2048,0)
        with contextlib.redirect_stdout(io.StringIO()):branches=p.entry.make_branches(p.TRAIN_GAMES,[2701],cfg)
        for b in branches:b.generator=torch.Generator().manual_seed(b.generator_seed)
        manifest=dict(training_protocol=p.PROTOCOL,train_games=list(p.TRAIN_GAMES),source_sha256={},
                      model=p.entry.base.goal.MODEL_ID,revision=p.entry.base.goal.REVISION,training_updates=0,adapter_loaded=True)
        runtime=dict(update=1,phase='collect',samples=samples,total_turns=2)
        checkpoint=p.save_training(self.root,model,head,optimizer,branches,manifest,runtime)
        expected=[torch.rand(3,generator=b.generator) for b in branches]
        saved_params={n:x.detach().clone() for n,x in model.named_parameters() if x.requires_grad}
        with torch.no_grad():
            for x in model.parameters():
                if x.requires_grad:x.add_(7)
            head.weight.add_(7)
        path,m,env,state=p.read_training(checkpoint)
        restored=p.restore_training(path,model,head,optimizer,env,state,'cpu')
        self.assertEqual(len(env['runtime']['samples']),2);self.assertTrue(optimizer.state)
        for n,x in model.named_parameters():
            if n in saved_params:torch.testing.assert_close(x,saved_params[n],rtol=0,atol=0)
        for b,want in zip(restored,expected):torch.testing.assert_close(torch.rand(3,generator=b.generator),want)

    def test_kl_guard_discards_batch_and_timeout_does_not_step(self):
        model,head,optimizer=self.model();samples=self.samples(model,head)
        for s in samples:s['old_log_probs']=s['old_log_probs']-3
        stats=p.update_policy(model,head,optimizer,samples,self.args,lambda *a,**kw:None,0)
        self.assertTrue(stats['kl_early_stop']);self.assertEqual(stats['optimizer_steps'],0)
        self.assertEqual(stats['adapter_delta_l2'],0)
        with self.assertRaises(TimeoutError):p.update_policy(model,head,optimizer,samples,self.args,lambda *a,**kw:None,0,deadline=0)
        self.assertFalse(optimizer.state)

    def test_baseline_protocol_and_balanced_default_budget(self):
        a=app.parse_args(['--check'])
        self.assertEqual(a.rounds*len(a.train_seeds)*len(p.TRAIN_GAMES),256)
        self.assertEqual(a.updates*256,8192)
        cfg=p.entry.base.settings(a.episode_turns,0)
        self.assertEqual((cfg.on_tokens,cfg.memory,cfg.hint_stuck_turns),(4192,10,50))


if __name__=='__main__':unittest.main()
