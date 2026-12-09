"""9B 재개 경계·설정 검증, CPU 복원 후 다음 업데이트 일치, 진입점 분기를 검증한다."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

import escape_checkpoint_qwen35_9b as checkpoint
import train_escape_ppo_qwen35_9b_followup as followup
from escape_ppo_resume import save_checkpoint
from escape_repeat_reward import RepeatMemoEpisode
import test_escape_ppo_resume as fixtures


def metadata():
    args=followup.parse_args(['--check'])
    settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    settings.update(rollout_turns=2,episode_turns=2,lora_rank=2,learning_rate=.01,value_learning_rate=.02)
    keys=['src/'+name for name in checkpoint.goal.SHARED_SOURCES]
    keys+=['src/qwen35_9b_config.py','src/escape_ppo_resume.py',
           'qwen35_env/pyproject.toml','qwen35_env/uv.lock','EscapeBench/data/game1-1-easy.yaml']
    return dict(model=checkpoint.goal.MODEL_ID,revision=checkpoint.goal.REVISION,
        game='game1-1-easy',instruction=followup.memo_instruction(),memo={'enabled':True},
        settings=settings,source_sha256=dict.fromkeys(keys,'same'),reward={'tool':.1})


class CheckpointTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.previous=metadata()
        (self.root/'manifest.json').write_text(json.dumps(self.previous))
        torch.manual_seed(7);random.seed(7)
        self.base=fixtures.TinyPolicy()
        self.model,self.head,self.optimizer=fixtures.components(self.base)
        fixtures.step(self.model,self.head,self.optimizer)
        self.samples=[dict(terminal=False,truncated=False,episode_id=0,episode_turn=0),
                      dict(terminal=False,truncated=True,episode_id=0,episode_turn=1,timeout_value=.5)]
        with patch.object(torch.cuda,'get_rng_state_all',return_value=[]):
            self.path=save_checkpoint(self.root,self.model,self.head,self.optimizer,self.samples,0,2)

    def test_cpu_restore_rng_and_next_optimizer_step_match(self):
        state,info=checkpoint.read_checkpoint(self.path,self.previous,'resume')
        self.assertEqual(info['recovery'],'episode_boundary')
        self.assertEqual(info['completed_train_turns'],2)
        fixtures.step(self.model,self.head,self.optimizer)
        model,head,optimizer=fixtures.components(self.base)
        checkpoint.restore_training(model,head,optimizer,self.path,state)
        with patch.object(torch.cuda,'device_count',return_value=0),patch.object(torch.cuda,'set_rng_state_all'):
            checkpoint.restore_rng(state)
        fixtures.step(model,head,optimizer)
        for k,v in self.model.state_dict().items():torch.testing.assert_close(model.state_dict()[k],v)
        for k,v in self.head.state_dict().items():torch.testing.assert_close(head.state_dict()[k],v)
        self.assertTrue(optimizer.state)

    def test_mid_episode_requires_explicit_reset(self):
        self.samples[-1]['truncated']=False
        torch.save(self.samples,self.root/'rollout_001.pt')
        with self.assertRaisesRegex(ValueError,'reset_episode'):
            checkpoint.read_checkpoint(self.path,self.previous,'resume')
        _,info=checkpoint.read_checkpoint(self.path,self.previous,'resume',True)
        self.assertEqual(info['recovery'],'explicit_episode_reset')
        self.assertEqual(info['discarded_game_turns'],2)
        self.assertFalse(info['exact_environment_resume'])

    def test_reward_change_requires_policy_initialization(self):
        current=copy.deepcopy(self.previous);current['reward']['repeat_penalty']=-.01
        with self.assertRaisesRegex(ValueError,'보상'):
            checkpoint.read_checkpoint(self.path,current,'resume')
        for mode in ['policy','evaluate']:
            state,info=checkpoint.read_checkpoint(self.path,current,mode)
            self.assertIsNone(state)
            self.assertEqual(info['completed_updates'],0)
        model,head,optimizer=fixtures.components(self.base)
        before=copy.deepcopy(head.state_dict())
        checkpoint.restore_adapter(model,self.path)
        self.assertFalse(optimizer.state)
        for k,v in head.state_dict().items():torch.testing.assert_close(v,before[k])

    def test_bad_revision_source_training_settings_and_counters_rejected(self):
        changes=[('revision','other'),('model','4B')]
        for key,value in changes:
            current=copy.deepcopy(self.previous);current[key]=value
            with self.assertRaises(ValueError):checkpoint.read_checkpoint(self.path,current,'resume')
        current=copy.deepcopy(self.previous);current['settings']['gamma']=.9
        with self.assertRaises(ValueError):checkpoint.read_checkpoint(self.path,current,'resume')
        current=copy.deepcopy(self.previous);current['source_sha256']['src/ppo_core.py']='changed'
        with self.assertRaises(ValueError):checkpoint.read_checkpoint(self.path,current,'evaluate')
        state=torch.load(self.path/'training_state.pt',weights_only=True)
        state['completed_train_turns']=17
        torch.save(state,self.path/'training_state.pt')
        with self.assertRaises(ValueError):checkpoint.read_checkpoint(self.path,self.previous,'resume')

    def test_repeat_source_hash_required_on_resume(self):
        previous=copy.deepcopy(self.previous);current=copy.deepcopy(self.previous)
        for obj in [previous,current]:obj['reward']['repeat_rule']='v1'
        previous['source_sha256']['src/escape_repeat_reward.py']='old'
        current['source_sha256']['src/escape_repeat_reward.py']='new'
        with self.assertRaises(ValueError):checkpoint.validate_parent(previous,current,'resume')

    def test_segment_boundary_must_be_final_update(self):
        self.samples[-1]['segment_truncated']=True
        torch.save(self.samples,self.root/'rollout_001.pt')
        with self.assertRaisesRegex(ValueError,'구간 종료'):
            checkpoint.read_checkpoint(self.path,self.previous,'resume')

    def test_smoke_parent_not_promoted(self):
        previous=copy.deepcopy(self.previous);previous['settings']['smoke']=True
        with self.assertRaisesRegex(ValueError,'smoke'):
            checkpoint.validate_parent(previous,self.previous,'policy')


class FollowupTests(unittest.TestCase):
    def test_cli_and_episode_mode(self):
        with patch.dict(os.environ,{},clear=True),contextlib.redirect_stderr(io.StringIO()):
            for flags in [[],['--check','--resume','a','--init_policy','b'],
                          ['--check','--reset_episode_on_resume'],['--check','--repeat_penalty','.1']]:
                with self.assertRaises(SystemExit):followup.parse_args(flags)
        args=followup.parse_args(['--check','--reward_mode','repeat'])
        episode=followup.new_episode(followup.runner.REPO_DIR/'data/game1-1-easy.yaml',args)
        self.assertIsInstance(episode,RepeatMemoEpisode)
        self.assertEqual(episode.tracker.settings()['repeat_penalty'],-.01)
        baseline=followup.parse_args(['--check'])
        self.assertNotIsInstance(followup.new_episode(followup.runner.REPO_DIR/'data/game1-1-easy.yaml',baseline),RepeatMemoEpisode)

    def test_rollout_reset_preserves_repeat_mode_and_bootstrap(self):
        args=followup.parse_args(['--check','--smoke','--reward_mode','repeat'])
        args.rollout_turns=3;args.episode_turns=2
        game=followup.runner.REPO_DIR/'data/game1-1-easy.yaml'
        episode=followup.new_episode(game,args)
        seen=[]
        def collect(*a,**kw):
            ep=a[4];self.assertIsInstance(ep,RepeatMemoEpisode)
            seen.append((ep.episode_id,ep.turn));ep.turn+=1
            return dict(reward=0.,terminal=False)
        with patch.object(followup.trainer,'collect_turn',side_effect=collect),patch.object(followup.trainer,'bootstrap_value',return_value=.5):
            samples,_=followup.collect_rollout(None,None,None,None,episode,args,Mock(),game,0,[],True)
        self.assertEqual(seen,[(0,0),(0,1),(1,0)])
        self.assertTrue(samples[-1]['segment_truncated'])

    def test_real_tokenizer_prompt_identical_in_both_reward_modes(self):
        tokenizer=followup.AutoTokenizer.from_pretrained(followup.goal.verified_snapshot(),local_files_only=True)
        args=followup.parse_args(['--check'])
        game=followup.runner.REPO_DIR/'data/game1-1-easy.yaml'
        baseline=followup.new_episode(game,args).inputs(tokenizer,args)
        args.reward_mode='repeat'
        episode=followup.new_episode(game,args)
        revised=episode.inputs(tokenizer,args)
        self.assertEqual(baseline[:3],revised[:3])
        self.assertEqual(episode.tracker.repeat.information_resets,1)
        episode.inputs(tokenizer,args)
        self.assertEqual(episode.tracker.repeat.information_resets,1)

    def run_stub(self,mode):
        base=nn.Linear(3,2);base.config=SimpleNamespace(hidden_size=2)
        model=nn.Linear(3,2);evaluations=[]
        def evaluate(model,head,tokenizer,generation,args,log,game,phase,*,episode_factory):
            ep=episode_factory(game,**followup.trainer.episode_reward_options(args))
            self.assertIsInstance(ep,RepeatMemoEpisode)
            evaluations.append(phase)
            return [dict(actual_escape=False,key_steps=0)]
        sample=dict(reward=.2,terminal=True,truncated=False,old_log_probs=torch.zeros(1),ref_log_probs=torch.zeros(1))
        with tempfile.TemporaryDirectory() as directory,contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,{'SLURM_JOB_ID':'CPU_STUB'}))
            for name,value in [('is_available',True),('get_device_name','CPU'),('max_memory_allocated',0),('max_memory_reserved',0)]:
                stack.enter_context(patch.object(torch.cuda,name,return_value=value))
            stack.enter_context(patch.object(followup.AutoTokenizer,'from_pretrained',return_value=Mock()))
            stack.enter_context(patch.object(followup.runner,'load_text_model',return_value=(base,{})))
            stack.enter_context(patch.object(followup.trainer,'attach_lora',return_value=(model,['target'])))
            stack.enter_context(patch.object(nn.Linear,'to',lambda self,*a,**kw:self))
            stack.enter_context(patch.object(followup.runner,'make_generation_config',return_value=SimpleNamespace(to_dict=lambda:{})))
            stack.enter_context(patch.object(followup.trainer,'evaluate',side_effect=evaluate))
            stack.enter_context(patch.object(followup,'collect_rollout',side_effect=lambda *a,**kw:([sample],a[4])))
            stack.enter_context(patch.object(followup.trainer,'prepare_advantages',return_value=1.))
            update=stack.enter_context(patch.object(followup.trainer,'update_policy',return_value=dict(optimizer_steps=1,adapter_delta_l2=.1)))
            save=stack.enter_context(patch.object(followup,'save_checkpoint',return_value=Path(directory)/'checkpoint'))
            restore=stack.enter_context(patch.object(followup,'restore_training'))
            adapter=stack.enter_context(patch.object(followup,'restore_adapter'))
            rng=stack.enter_context(patch.object(followup,'restore_rng'))
            stack.enter_context(patch.object(followup,'read_checkpoint',return_value=({},dict(completed_updates=2,completed_train_turns=16,next_episode_id=1,mode=mode))))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            flags=['--smoke','--reward_mode','repeat','--log_dir',directory]
            if mode!='fresh':flags += [{'resume':'--resume','policy':'--init_policy','evaluate':'--eval_checkpoint'}[mode],'fixture']
            followup.main(flags)
            root=next(Path(directory).iterdir())
            result=json.loads((root/'summary.json').read_text())
            manifest=json.loads((root/'manifest.json').read_text())
            self.assertEqual(result['reason'],'completed')
            self.assertEqual(manifest['reward']['repeat_penalty'],-.01)
            if mode=='evaluate':
                self.assertEqual(evaluations,['checkpoint_eval']);update.assert_not_called();save.assert_not_called()
                self.assertEqual(result['completed_updates'],0)
                adapter.assert_called_once();self.assertFalse(any(p.requires_grad for p in model.parameters()))
            elif mode=='resume':
                self.assertEqual(evaluations,['after']);restore.assert_called_once();rng.assert_called_once()
                self.assertEqual(result['completed_updates'],3)
                self.assertEqual(save.call_args.args[-2:],(2,24))
            else:
                self.assertEqual(evaluations,['before','after']);self.assertEqual(result['completed_updates'],1)
                restore.assert_not_called()
                if mode=='policy':adapter.assert_called_once()

    def test_main_fresh(self):self.run_stub('fresh')
    def test_main_resume(self):self.run_stub('resume')
    def test_main_policy(self):self.run_stub('policy')
    def test_main_evaluate(self):self.run_stub('evaluate')


if __name__=='__main__':unittest.main()
