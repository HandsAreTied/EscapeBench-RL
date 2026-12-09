"""9B 메타 구조와 작은 CPU 모델의 실제 PPO 갱신·메모 리셋·저장을 검증한다."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock,patch

import torch
from torch import nn
from transformers import Qwen3_5Config,Qwen3_5TextConfig,Qwen3_5ForCausalLM

import train_escape_ppo_qwen35_9b as pilot


def tiny_model():
    config=Qwen3_5TextConfig(vocab_size=64,hidden_size=32,intermediate_size=64,num_hidden_layers=2,
        num_attention_heads=4,num_key_value_heads=2,head_dim=8,linear_num_key_heads=2,
        linear_num_value_heads=4,linear_key_head_dim=8,linear_value_head_dim=8,
        layer_types=['linear_attention','full_attention'],max_position_embeddings=128,
        attention_dropout=0.,rope_parameters=dict(rope_type='default',rope_theta=10000.,
            partial_rotary_factor=1.,mrope_section=[2,1,1]))
    return Qwen3_5ForCausalLM(config)


class PilotTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)

    def test_default_budget_and_slurm_guard(self):
        with patch.dict(os.environ,{},clear=True),contextlib.redirect_stderr(io.StringIO()):
            args=pilot.parse_args(['--check'])
            self.assertEqual(args.updates*args.rollout_turns,512)
            self.assertEqual((args.eval_turns,args.eval_seeds),(2048,[202]))
            self.assertEqual((args.hint_stuck_turns,args.hint_window_turns),(50,10))
            self.assertEqual(args.loop_penalty,-.02)
            with self.assertRaises(SystemExit):pilot.parse_args([])
            with self.assertRaises(SystemExit):pilot.parse_args(['--check','--updates','0'])

    def test_smoke_is_one_update_and_separate_short_evaluation(self):
        args=pilot.parse_args(['--check','--smoke'])
        self.assertEqual((args.updates,args.rollout_turns,args.episode_turns),(1,8,4))
        self.assertEqual((args.eval_turns,args.eval_seeds),(8,[101]))

    def test_actual_9b_meta_lora_targets_without_weight_allocation(self):
        config=Qwen3_5Config.from_pretrained(pilot.goal.verified_snapshot(),local_files_only=True).text_config
        with torch.device('meta'):
            base=Qwen3_5ForCausalLM(config)
            model,targets=pilot.trainer.attach_lora(base,8)
        self.assertEqual(len(targets),152)
        self.assertEqual(config.hidden_size,4096)
        self.assertTrue(all(p.device.type=='meta' for p in model.parameters()))
        self.assertTrue(all('lora_' in n for n,p in model.named_parameters() if p.requires_grad))

    def test_cpu_optimizer_changes_adapter_and_value_but_not_reference(self):
        torch.manual_seed(9)
        model,_=pilot.trainer.attach_lora(tiny_model(),2)
        head=nn.Linear(32,1)
        nn.init.zeros_(head.weight);nn.init.zeros_(head.bias)
        args=pilot.parse_args(['--check'])
        args.ppo_epochs=1
        args.minibatch_turns=1
        ids=torch.tensor([[1,2,3,4,5,6]])
        model.eval()
        with torch.no_grad():
            old,values=pilot.trainer.policy_stats(model,head,ids,3,args.temperature)
            with model.disable_adapter():
                reference,_=pilot.trainer.policy_stats(model,head,ids,3,args.temperature,with_values=False)
        frozen={n:p.detach().clone() for n,p in model.named_parameters() if not p.requires_grad}
        samples=[dict(input_ids=ids,old_log_probs=old,old_values=values,ref_log_probs=reference,
                      reward=1.,terminal=True,truncated=False,episode_id=0,episode_turn=0)]
        pilot.trainer.prepare_advantages(samples,0.,args)
        optimizer=torch.optim.AdamW([p for p in model.parameters() if p.requires_grad]+list(head.parameters()),lr=1e-3)
        original_to=torch.Tensor.to
        def cpu_to(tensor,*a,**kw):
            if a and a[0]=='cuda':a=('cpu',*a[1:])
            return original_to(tensor,*a,**kw)
        events=[]
        # 공통 업데이트의 장치 이동만 CPU로 치환하고 forward/backward/optimizer는 실제 수행한다.
        with patch.object(torch.Tensor,'to',cpu_to):
            stats=pilot.trainer.update_policy(model,head,optimizer,samples,args,
                lambda event,**fields:events.append((event,fields)),0)
        self.assertGreater(stats['adapter_delta_l2'],0.)
        self.assertEqual(stats['optimizer_steps'],1)
        self.assertGreater(float(head.weight.detach().abs().sum()),0.)
        for name,p in model.named_parameters():
            if name in frozen:torch.testing.assert_close(p,frozen[name])
        with torch.no_grad(),model.disable_adapter():
            ref_after,_=pilot.trainer.policy_stats(model,head,ids,3,args.temperature,with_values=False)
        torch.testing.assert_close(ref_after,reference)
        with tempfile.TemporaryDirectory() as directory,patch.object(torch.cuda,'get_rng_state_all',return_value=[]):
            saved=pilot.save_checkpoint(Path(directory),model,head,optimizer,samples,0,1)
            self.assertTrue((saved/'adapter_model.safetensors').is_file())
            state=torch.load(saved/'training_state.pt',map_location='cpu',weights_only=True)
            self.assertEqual(state['completed_train_turns'],1)
            self.assertTrue(state['optimizer']['state'])

    def test_reset_keeps_memo_episode_and_bootstraps_before_reset(self):
        args=pilot.parse_args(['--check','--smoke'])
        args.rollout_turns=3;args.episode_turns=2
        game=pilot.runner.REPO_DIR/'data/game1-1-easy.yaml'
        episode=pilot.new_episode(game,args)
        seen=[]
        def collect(model,head,tokenizer,generation,episode,*a,**kw):
            self.assertIsInstance(episode,pilot.MemoEpisode)
            self.assertEqual(len(episode.memo.records),0)
            seen.append((episode.episode_id,episode.turn))
            episode.turn+=1
            return dict(reward=0.,terminal=False)
        finished=[]
        with patch.object(pilot.trainer,'collect_turn',side_effect=collect), \
             patch.object(pilot.trainer,'bootstrap_value',return_value=2.) as bootstrap:
            samples,episode=pilot.collect_rollout(None,None,None,None,episode,args,Mock(),game,0,
                                                 finished,final_update=True)
        self.assertEqual(seen,[(0,0),(0,1),(1,0)])
        self.assertEqual(bootstrap.call_count,2)
        self.assertEqual(finished[0]['end_reason'],'episode_limit')
        self.assertTrue(samples[1]['truncated'])
        self.assertTrue(samples[2]['segment_truncated'])
        self.assertEqual(samples[2]['timeout_value'],2.)
        self.assertIsInstance(episode,pilot.MemoEpisode)

    def test_main_records_9b_memo_before_after_and_checkpoint(self):
        args_seen=[]
        base=nn.Linear(3,2)
        base.config=SimpleNamespace(hidden_size=2)
        model=nn.Linear(3,2)
        events=[]
        sample=dict(reward=.2,terminal=True,truncated=False,
                    old_log_probs=torch.zeros(1),ref_log_probs=torch.zeros(1))
        def collect(*a,**kw):return [sample],a[4]
        def evaluate(model,head,tokenizer,generation,args,log,game,phase,*,episode_factory):
            self.assertIs(episode_factory,pilot.MemoEpisode)
            args_seen.append((phase,args.eval_turns,args.eval_seeds))
            return [dict(actual_escape=False,key_steps=0,turns=8)]
        with tempfile.TemporaryDirectory() as directory,contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,{'SLURM_JOB_ID':'CPU_STUB_ONLY'}))
            for name,value in (('is_available',True),('get_device_name','CPU_STUB'),
                               ('max_memory_allocated',0),('max_memory_reserved',0)):
                stack.enter_context(patch.object(torch.cuda,name,return_value=value))
            stack.enter_context(patch.object(pilot.AutoTokenizer,'from_pretrained',return_value=Mock()))
            loader=stack.enter_context(patch.object(pilot.runner,'load_text_model',return_value=(base,{})))
            stack.enter_context(patch.object(pilot.trainer,'attach_lora',return_value=(model,['target'])))
            stack.enter_context(patch.object(nn.Linear,'to',lambda self,*a,**kw:self))
            stack.enter_context(patch.object(pilot.runner,'make_generation_config',
                return_value=SimpleNamespace(to_dict=lambda:{})))
            stack.enter_context(patch.object(pilot.trainer,'evaluate',side_effect=evaluate))
            stack.enter_context(patch.object(pilot,'collect_rollout',side_effect=collect))
            stack.enter_context(patch.object(pilot.trainer,'prepare_advantages',return_value=1.))
            stack.enter_context(patch.object(pilot.trainer,'update_policy',
                return_value=dict(optimizer_steps=1,adapter_delta_l2=.1)))
            save=stack.enter_context(patch.object(pilot,'save_checkpoint',return_value=Path(directory)/'checkpoint_001'))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            pilot.main(['--smoke','--log_dir',directory])
            loader.assert_called_once_with(pilot.goal.verified_snapshot())
            save.assert_called_once()
            root=next(Path(directory).iterdir())
            manifest=json.loads((root/'manifest.json').read_text())
            summary=json.loads((root/'summary.json').read_text())
            self.assertEqual(manifest['model'],'Qwen/Qwen3.5-9B')
            self.assertEqual(manifest['instruction'],pilot.memo_instruction())
            self.assertFalse(manifest['policy_origin']['prior_4b_adapter_loaded'])
            self.assertEqual((summary['completed_updates'],summary['completed_train_turns']),(1,8))
            self.assertEqual(summary['reason'],'completed')
            self.assertEqual(args_seen,[('before',8,[101]),('after',8,[101])])
            self.assertTrue((root/'source/src/escape_ppo_resume.py').is_file())
            self.assertEqual(pilot.runner.MODEL_ID,'Qwen/Qwen3.5-4B')


if __name__=='__main__':
    unittest.main()
