"""Feature leakage, real demonstrations, alternating updates and exact resume."""
from contextlib import redirect_stdout
from dataclasses import asdict
import copy
import io
import json
from pathlib import Path
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from escape_gail import (FEATURES, FEATURE_VERSION, EXPERT_ROOT, TRAIN_GAMES, GailConfig,
                         GailEvaluator, PublicHistory, load_experts)
import train_escape_gail as app
import test_escape_sft_ppo as fixture_module


def event(action='click(1)', feedback='Nothing happens.'):
    return dict(observation="Scene Description:\nYou are in the scene 'room'.\nPossible Actions:\n"
        "Here are all items:\n<1> box\nHere are nearby scenes that you can perform 'move':\n<2> To hall\n"
        'Tools in Bag:\n<1> key: A metal tool.\n', action=action, feedback=feedback, error_type=None)


class GailCoreTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.train, cls.holdout, cls.sources = load_experts()

    def evaluator(self, **kw):
        return GailEvaluator(self.train, self.holdout, self.sources, GailConfig(**kw))

    def samples(self, version=0):
        return [dict(game=g, policy_version=version, gail_features=PublicHistory().encode(event('apply(99,1)')),
                     reward=-.001, reward_components={'step_cost':-.001}, terminal=False) for g in TRAIN_GAMES]

    def test_actual_demonstrations_are_split_by_whole_trajectory(self):
        self.assertEqual([len(self.train[g]) for g in TRAIN_GAMES], [111,81])
        self.assertEqual([len(self.holdout[g]) for g in TRAIN_GAMES], [108,87])
        self.assertEqual(len(self.sources),4)
        self.assertFalse(any('3-2' in p for p in self.sources))
        for g in TRAIN_GAMES:
            self.assertEqual(self.train[g].shape[1],len(FEATURES))

    def test_safe_time_slice_is_resumable_but_smoke_and_unsafe_stop_fail(self):
        args=SimpleNamespace(updates=64,smoke=False)
        report=dict(reason='soft_time_limit',completed_updates=2,safe_boundary=True,latest_checkpoint='/saved')
        self.assertFalse(app.validate_completion(report,args))
        with self.assertRaises(ValueError):app.validate_completion(dict(report,safe_boundary=False),args)
        with self.assertRaises(ValueError):app.validate_completion(dict(report,reason='error'),args)
        with self.assertRaises(ValueError):app.validate_completion(dict(report,reason='completed'),args)
        with self.assertRaises(ValueError):app.validate_completion(report,SimpleNamespace(updates=64,smoke=True))
        self.assertTrue(app.validate_completion(dict(report,reason='completed',completed_updates=64),args))

    def test_private_fields_plan_answer_and_names_do_not_enter_features(self):
        original = event('input("1931",1)')
        changed = copy.deepcopy(original)
        changed.update(game='game3-2-easy',key_steps=999,actual_escape=True,new_tools=['secret'],
                       plan_after='Expert text',reasoning='secret',raw_output='different style')
        changed['observation']=changed['observation'].replace('room','renamed').replace('box','safe').replace('key:','rope:')
        changed['action']='input("The Persistence of Memory, 1931",1)'
        self.assertEqual(PublicHistory().encode(original),PublicHistory().encode(changed))

    def test_history_resets_and_public_observation_changes_clear_exact_failure(self):
        history=PublicHistory(); first=history.encode(event()); second=history.encode(event())
        self.assertEqual(first[FEATURES.index('same_action_observation_failed')],0)
        self.assertEqual(second[FEATURES.index('same_action_observation_failed')],1)
        changed=event();changed['observation']+='\nA new clue is visible.'
        self.assertEqual(history.encode(changed)[FEATURES.index('same_action_observation_failed')],0)
        e=self.evaluator();e.encode(event(),'branch',0)
        self.assertEqual(e.encode(event(),'branch',1),first)

    def test_input_whitespace_and_new_password_are_not_collapsed(self):
        history=PublicHistory();history.encode(event('input("a b", 1)'))
        out=history.encode(event('input("ab", 1)'))
        self.assertEqual(out[FEATURES.index('same_action_observation_failed')],0)
        self.assertEqual(out[FEATURES.index('listed_targets_valid')],1)

    def test_fit_is_balanced_relabels_rewards_and_does_not_use_holdout(self):
        a=self.evaluator();b=self.evaluator()
        b.holdout={g:torch.zeros_like(v) for g,v in self.holdout.items()}
        samples=self.samples();report=a.fit_and_score(samples);b.fit_and_score(self.samples())
        self.assertGreater(report['parameter_delta_l2'],0)
        for p,q in zip(a.model.parameters(),b.model.parameters()):torch.testing.assert_close(p,q,atol=0,rtol=0)
        for s in samples:
            self.assertAlmostEqual(s['reward'],s['reward_components']['gail']-.001)
            self.assertEqual(s['environment_reward'],-.001)
            self.assertLessEqual(abs(s['reward_components']['gail']),.5)
        count=a.version
        self.assertTrue(a.fit_and_score(samples)['reused_ready'])
        self.assertEqual(a.version,count)

    def test_separable_expert_gets_higher_score_and_test_samples_rejected(self):
        positives={g:torch.ones(8,len(FEATURES)) for g in TRAIN_GAMES}
        e=GailEvaluator(positives,positives,{},GailConfig(steps=50))
        samples=self.samples()
        for s in samples:s['gail_features']=[0.]*len(FEATURES)
        e.fit_and_score(samples)
        with torch.no_grad():self.assertGreater(float(e.model(torch.ones(1,len(FEATURES)))),float(e.model(torch.zeros(1,len(FEATURES)))))
        samples[0]['game']='game3-2-easy'
        with self.assertRaisesRegex(ValueError,'Train'):e.fit_and_score(samples)

    def test_state_roundtrip_next_discriminator_update_exact_and_rng_isolated(self):
        before=torch.get_rng_state().clone();a=self.evaluator()
        torch.testing.assert_close(torch.get_rng_state(),before,atol=0,rtol=0)
        a.fit_and_score(self.samples());a.encode(event(),'branch',0)
        state=a.state_dict();b=self.evaluator();b.load_state_dict(state)
        sa,sb=self.samples(1),self.samples(1)
        a.fit_and_score(sa);b.fit_and_score(sb)
        self.assertEqual(sa,sb)
        for p,q in zip(a.model.parameters(),b.model.parameters()):torch.testing.assert_close(p,q,atol=0,rtol=0)
        self.assertEqual(a.encode(event(),'branch',0),b.encode(event(),'branch',0))
        torch.testing.assert_close(torch.get_rng_state(),before,atol=0,rtol=0)

    def test_transaction_rolls_back_on_signal(self):
        e=self.evaluator();samples=self.samples();before=copy.deepcopy(samples);state=e.state_dict()
        with app.protocol_context(e),patch.object(app,'CORE_ADVANTAGES',side_effect=KeyboardInterrupt):
            with self.assertRaises(KeyboardInterrupt):app.advantages(samples,{},None)
        self.assertEqual(samples,before);self.assertEqual(e.version,0)
        for k,p in e.model.state_dict().items():torch.testing.assert_close(p,state['model'][k],atol=0,rtol=0)


class GailIntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixture_module.SftPpoTests.setUpClass()

    def setUp(self):
        self.f=fixture_module.SftPpoTests(methodName='runTest');self.f.setUp()
        self.addCleanup(self.f.doCleanups)
        self.args=app.parse_args(['--check','--smoke','--train_seeds','2701'])
        self.args.rounds=1;self.args.lora_rank=2
        self.engine=app.make_engine(self.args)
        self.manifest=dict(self.f.manifest,method='SFT+GAIL-PPO',training_protocol=app.PROTOCOL,
            settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(self.args).items()},
            gail_config=asdict(self.engine.config),gail_feature_version=FEATURE_VERSION,gail_features=FEATURES,
            expert_sources=self.engine.sources)
        self.samples=copy.deepcopy(self.f.samples)
        for i,s in enumerate(self.samples):s['gail_features']=PublicHistory().encode(event('memo()' if i else 'apply(99,1)'))

    def save(self,phase,samples,update=0):
        f=self.f
        with redirect_stdout(io.StringIO()):fps=app.original.fingerprints(f.branches,f.tokenizer,f.cfg)
        runtime=dict(update=update,total_turns=len(samples),samples=samples,phase=phase,fingerprints=fps)
        with app.protocol_context(self.engine):
            return app.save_training(f.root,f.model,f.head,f.optimizer,f.branches,self.manifest,runtime)

    def prepare_advantages(self):
        with app.protocol_context(self.engine):
            return app.ppo.advantages(self.samples,{b.id:0. for b in self.f.branches},self.args)

    def test_real_ppo_updates_actor_and_critic_with_frozen_discriminator_reference(self):
        f=self.f;self.prepare_advantages()
        disc=copy.deepcopy(self.engine.model.state_dict());ref=app.tensor_digest(app.adapter_state(f.model,app.REFERENCE))
        with app.protocol_context(self.engine),app.potential.isolated_protocol(self.args):
            result=app.ppo.update_policy(f.model,f.head,f.optimizer,self.samples,self.args,lambda *a,**k:None,0)
        self.assertGreater(result['adapter_delta_l2'],0);self.assertGreater(result['optimizer_steps'],0)
        self.assertGreater(float(f.head.weight.detach().abs().sum()),0)
        self.assertEqual(ref,app.tensor_digest(app.adapter_state(f.model,app.REFERENCE)))
        for k,v in self.engine.model.state_dict().items():torch.testing.assert_close(v,disc[k],atol=0,rtol=0)

    def test_ready_checkpoint_resume_reuses_disc_and_next_ppo_is_exact(self):
        f=self.f;self.prepare_advantages();path=self.save('ready',self.samples)
        wanted=None
        for _ in range(2):
            _,manifest,env,state=app.read_checkpoint(path)
            f.restore(path,env,state)
            engine=app.make_engine(self.args);engine.load_state_dict(env['runtime']['gail'])
            samples=env['runtime']['samples']
            with app.protocol_context(engine),app.potential.isolated_protocol(self.args):
                stats=app.ppo.advantages(samples,{b.id:0. for b in f.branches},self.args)
                self.assertTrue(stats['discriminator']['reused_ready'])
                app.ppo.update_policy(f.model,f.head,f.optimizer,samples,self.args,lambda *a,**k:None,0)
            actual={**f.model.state_dict(),**{'critic.'+k:v for k,v in f.head.state_dict().items()}}
            if wanted is None:wanted=copy.deepcopy(actual)
            else:
                for k,v in actual.items():torch.testing.assert_close(v,wanted[k],atol=0,rtol=0)
            self.assertEqual(engine.version,1)

    def test_partial_checkpoint_history_and_config_integrity(self):
        self.engine.encode(event(),'branch',0)
        path=self.save('collect',self.samples[:1])
        _,_,env,_=app.read_checkpoint(path)
        restored=app.make_engine(self.args);restored.load_state_dict(env['runtime']['gail'])
        self.assertEqual(self.engine.encode(event(),'branch',0),restored.encode(event(),'branch',0))
        changed=copy.deepcopy(env['runtime']['gail']);changed['sources']={}
        with self.assertRaisesRegex(ValueError,'mismatch'):restored.load_state_dict(changed)

    def test_actual_collection_captures_public_features_without_reward_leakage(self):
        f=self.f;b=f.branches[0];p=b.prepare(f.tokenizer,f.cfg);p['ids']=[1,2,3]
        text='Plan: Review observed clues.\nAction: memo()'
        decoded=dict(raw_output=text,output_without_eos=text,stopped_on_eos=True,stop_token_id=0,generation_truncated=False)
        with app.protocol_context(self.engine),app.potential.isolated_protocol(self.args):
            with patch.object(app.entry,'try_generate',return_value=[(decoded,[4,5,6])]):
                rows=app.original.consume_batch(f.model,f.head,f.tokenizer,None,[p],f.cfg,0,float('inf'),lambda *a,**k:None)
        self.assertEqual(len(rows[0]['gail_features']),len(FEATURES))
        self.assertNotIn('gail_version',rows[0])  # Scoring is delayed until the full rollout.
        self.assertEqual(rows[0]['gail_features'][FEATURES.index('action_memo')],1)

    def test_two_update_training_loop_saves_complete_gail_checkpoint(self):
        f=self.f;logs=[]
        text='Plan: Review observed clues.\nAction: memo()'
        decoded=dict(raw_output=text,output_without_eos=text,stopped_on_eos=True,stop_token_id=0,generation_truncated=False)
        def generate(model,tokenizer,generation,prepared,deadline):
            # Preserve distinct observations in the tiny-vocabulary fixture;
            # identical inputs/actions with opposite normalized advantages cancel.
            for p in prepared:p['ids']=[1,2,3+TRAIN_GAMES.index(p['branch'].game_name)]
            return [(decoded,[4,5,6]) for p in prepared]
        def log(kind,**fields):logs.append((kind,fields))
        value_fn=app.potential.input_value
        runtime=dict(update=0,total_turns=0,samples=[],phase='collect')
        with app.protocol_context(self.engine),app.potential.isolated_protocol(self.args),redirect_stdout(io.StringIO()):
            with patch.object(app.entry,'try_generate',side_effect=generate), \
                 patch.object(app.ppo,'input_value',side_effect=lambda model,head,ids:value_fn(model,head,[1,2,3])), \
                 patch.object(torch.cuda,'reset_peak_memory_stats'), \
                 patch.object(app.entry,'memory_stats',return_value=dict(device_used_bytes=0,reserved_bytes=0,peak_allocated_bytes=0,total_bytes=1)):
                result=app.original.train(f.model,f.head,f.optimizer,f.tokenizer,None,f.branches,f.cfg,self.args,
                    f.root,self.manifest,runtime,log,time.monotonic())
        self.assertEqual(result['reason'],'completed');self.assertEqual(result['completed_updates'],2)
        self.assertEqual(result['total_train_turns'],4)
        _,_,env,_=app.read_checkpoint(result['latest_checkpoint'])
        self.assertEqual(env['runtime']['phase'],'collect');self.assertEqual(env['runtime']['gail']['version'],2)
        self.assertEqual([fields['discriminator']['version'] for kind,fields in logs if kind=='update'],[1,2])


if __name__=='__main__':
    unittest.main()
