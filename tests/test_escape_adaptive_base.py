"""원본 대조 조건·실제 수집기 전환·학습 없음·중단 기록을 CPU에서 검사한다."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn

import play_escape_qwen35_9b_adaptive_base as base
import test_escape_adaptive_ppo as cpu_fixture


class BaseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference=base.read_reference()
        cls.tokenizer=base.AutoTokenizer.from_pretrained(base.goal.verified_snapshot(),local_files_only=True)
        cls.game=base.runner.REPO_DIR/'data/game1-1-easy.yaml'

    def settings(self, flags=None):
        return base.evaluation_settings(self.reference,base.parse_args(['--check',*(flags or [])]))

    def test_default_conditions_match_paired_reference(self):
        settings=self.settings()
        reward=base.followup.new_episode(self.game,settings).tracker.settings()
        self.assertTrue(base.validate_conditions(self.reference,settings,reward))
        self.assertEqual(settings.eval_seeds,[202,303])
        self.assertEqual(settings.eval_turns,2048)
        self.assertEqual(settings.reasoning_trigger,3)
        self.assertFalse(hasattr(settings,'init_policy'))
        self.assertFalse(hasattr(settings,'updates'))
        self.assertFalse(base.validate_conditions(self.reference,self.settings(['--eval_turns','64']),reward))

    def test_condition_drift_and_cli_training_options_are_rejected(self):
        settings=self.settings();reward=base.followup.new_episode(self.game,settings).tracker.settings()
        for key,value in [('reasoning_trigger',4),('hint_stuck_turns',0),('temperature',1.),('max_new_tokens',128)]:
            other=copy.copy(settings);setattr(other,key,value)
            with self.subTest(key=key),self.assertRaises(ValueError):base.validate_conditions(self.reference,other,reward)
        with self.assertRaises(ValueError):base.validate_conditions(self.reference,settings,dict(reward,escape=100.))
        with patch.dict(os.environ,{},clear=True),contextlib.redirect_stderr(io.StringIO()):
            for flags in [[],['--check','--init_policy','x'],['--check','--updates','1'],
                          ['--check','--eval_turns','0'],['--check','--eval_seeds','202','202']]:
                with self.assertRaises(SystemExit):base.parse_args(flags)

    def test_both_initial_prompts_equal_prior_ppo_preflight(self):
        settings=self.settings()
        actual=base.adaptive.cpu_inputs(base.followup.new_episode(self.game,settings),self.tokenizer,settings)
        old=Path('/mnt/nas/jaehyun/RL_Project/logs/validation/adaptive_ppo_20261126/full/20261126_020347_494a9681/preflight.json')
        expected=json.loads(old.read_text())['adaptive_inputs']
        self.assertEqual(actual,expected)
        # 실제 job1132-before 첫 관찰/메시지까지 같은지 검사한다.
        with (base.REFERENCE_RUN/'events.jsonl').open() as stream:
            first=next(json.loads(line) for line in stream if json.loads(line)['event']=='step')
        ep=base.followup.new_episode(self.game,settings)
        obs,messages,_,_,_=ep.inputs(self.tokenizer,base.adaptive.turn_args(settings,False))
        self.assertEqual(messages,first['input_messages'])
        self.assertEqual(obs,first['observation'])

    def test_adapter_rejected_and_base_frozen(self):
        model=nn.Linear(2,2)
        base.freeze_base(model)
        self.assertFalse(model.training)
        self.assertFalse(any(p.requires_grad for p in model.parameters()))
        model.peft_config={'default':'fixture'}
        with self.assertRaises(ValueError):base.freeze_base(model)
        other=nn.Module();other.register_parameter('lora_A',nn.Parameter(torch.ones(1)))
        with self.assertRaises(ValueError):base.freeze_base(other)

    def run_cpu_main(self,interrupt=False):
        model=nn.Linear(2,2)
        model.generation_config=SimpleNamespace(eos_token_id=[self.tokenizer.eos_token_id])
        weights=copy.deepcopy(model.state_dict());calls=[]
        def generate(**kw):
            if interrupt and len(calls)==4:raise KeyboardInterrupt('CPU 중단 fixture')
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            calls.append(kw['generation_config'].max_new_tokens)
            text='Think.</think>Action: memo()' if len(calls)%4==0 else 'bad'
            response=self.tokenizer.encode(text,add_special_tokens=False)+[self.tokenizer.eos_token_id]
            return torch.cat([kw['input_ids'],torch.tensor([response])],dim=1)
        model.generate=Mock(side_effect=generate)
        with tempfile.TemporaryDirectory() as temp,contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,{'SLURM_JOB_ID':'CPU_FIXTURE'}))
            for key,value in [('is_available',True),('get_device_name','CPU fixture'),('max_memory_allocated',0),('max_memory_reserved',0)]:
                stack.enter_context(patch.object(torch.cuda,key,return_value=value))
            stack.enter_context(patch.object(base.AutoTokenizer,'from_pretrained',return_value=self.tokenizer))
            stack.enter_context(patch.object(base.runner,'load_text_model',return_value=(model,{})))
            stack.enter_context(patch.object(torch.optim,'AdamW',side_effect=AssertionError('optimizer 생성')))
            stack.enter_context(patch.object(base.followup.trainer,'attach_lora',side_effect=AssertionError('LoRA 생성')))
            stack.enter_context(patch.object(base.followup.trainer,'update_policy',side_effect=AssertionError('PPO 업데이트')))
            stack.enter_context(patch.object(base.followup.trainer,'policy_stats',side_effect=AssertionError('학습 확률 계산')))
            stack.enter_context(cpu_fixture.cpu_device())
            flags=['--eval_turns','4','--log_dir',temp]
            if interrupt:
                with self.assertRaises(SystemExit) as stop:base.main(flags)
                self.assertEqual(stop.exception.code,130)
            else:base.main(flags)
            root=next(Path(temp).iterdir())
            summary=json.loads((root/'summary.json').read_text())
            manifest=json.loads((root/'manifest.json').read_text())
            rows=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
            self.assertEqual(summary['training_updates'],0)
            self.assertFalse(summary['adapter_loaded'])
            self.assertIsNone(manifest['policy_origin']['checkpoint'])
            self.assertFalse(list(root.glob('checkpoint_*')))
            for k,v in weights.items():torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
        return summary,rows,calls

    def test_main_uses_real_mixed_evaluation_without_training(self):
        summary,rows,calls=self.run_cpu_main()
        self.assertEqual(summary['reason'],'completed')
        self.assertEqual([s['seed'] for s in summary['evaluations']],[202,303])
        self.assertEqual([s['reasoning_on_turns'] for s in summary['evaluations']],[1,1])
        self.assertEqual(calls,[256,256,256,2048]*2)
        steps=[r for r in rows if r['event']=='step']
        self.assertEqual([r['thinking'] for r in steps],[False,False,False,True]*2)
        self.assertEqual(steps[3]['reward'],0.)

    def test_interruption_preserves_completed_seed_results(self):
        summary,rows,calls=self.run_cpu_main(interrupt=True)
        self.assertEqual(summary['reason'],'interrupted')
        self.assertEqual(len(summary['evaluations']),1)
        self.assertEqual(summary['evaluations'][0]['seed'],202)
        self.assertEqual(rows[-1]['event'],'end')

    def test_check_never_loads_model(self):
        with tempfile.TemporaryDirectory() as temp,patch.object(base.runner,'load_text_model',side_effect=AssertionError('가중치 로드')),contextlib.redirect_stdout(io.StringIO()):
            base.main(['--check','--log_dir',temp])
            root=next(Path(temp).iterdir())
            result=json.loads((root/'preflight.json').read_text())
            self.assertFalse(result['gpu_used'])
            self.assertFalse(result['model_weights_loaded'])
            self.assertTrue(result['comparison_reference']['paired_eval_settings_match'])


if __name__=='__main__':unittest.main()
