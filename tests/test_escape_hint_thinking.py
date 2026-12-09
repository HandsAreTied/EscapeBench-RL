"""힌트 최초 노출/재발행과 실제 평가 수집기 연결을 CPU에서 검사한다."""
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

import escape_hint_thinking as probe
import play_escape_qwen35_9b_reasoning_probe as entry
import test_escape_adaptive_ppo as cpu_fixture


class HintTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.reference=entry.read_reference()
        cls.tokenizer=entry.AutoTokenizer.from_pretrained(entry.goal.verified_snapshot(),local_files_only=True)
        cls.game=entry.runner.REPO_DIR/'data/game1-1-easy.yaml'

    def settings(self,flags=()):
        return entry.evaluation_settings(self.reference,entry.parse_args(['--check',*flags]))

    def test_defaults_and_guards(self):
        settings=self.settings()
        self.assertEqual(settings.on_tokens,4192)
        self.assertEqual(settings.reasoning_policy,'hint')
        self.assertEqual(settings.context_limit,8032)
        self.assertEqual(entry.parse_args(['--check']).policy,'032')
        reward=probe.new_episode(self.game,settings).tracker.settings()
        self.assertTrue(entry.validate_conditions(self.reference,settings,reward))
        for key,value in [('context_limit',8000),('temperature',1.),('hint_stuck_turns',10)]:
            altered=copy.copy(settings);setattr(altered,key,value)
            with self.assertRaises(ValueError):entry.validate_conditions(self.reference,altered,reward)
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [('--on_tokens','4096'),('--updates','1'),('--eval_turns','0')]:
                with self.assertRaises(SystemExit):entry.parse_args(['--check',*flags])

    def test_real_hint_lifecycle_first_exposure_only(self):
        settings=self.settings();ep=probe.new_episode(self.game,settings)
        on=[];visible=[]
        score=dict(new_tools=[],new_progress_count=0,actual_escape=False)
        for turn in range(111):
            selected=ep.select(settings)
            on.append(selected.thinking);visible.append(bool(ep.current_hint()))
            ep.reasoning_controller.finish(parse_error='invalid',action=None,feedback='error')
            ep.hints.observe({},score)
        self.assertEqual([i for i,x in enumerate(on) if x],[50,100])
        self.assertTrue(all(visible[50:60]))
        self.assertFalse(visible[60])
        ep.hints.remaining=10
        ep.hints.active=dict(text='CPU hint',reference_index=0)
        self.assertTrue(ep.select(settings).thinking)
        ep.hints.observe(dict(action='memo()',action_targets=[],scene_before='fixture'),dict(score,new_progress_count=1))
        self.assertFalse(ep.select(settings).thinking)

    def test_failure_policy_2048_preserves_previous_prompts(self):
        settings=self.settings(['--reasoning_policy','failure','--on_tokens','2048'])
        old=entry.followup.new_episode(self.game,settings)
        new=probe.new_episode(self.game,settings)
        for thinking in (False,True):
            old.reasoning_controller.streak=new.reasoning_controller.streak=3 if thinking else 0
            before=old.inputs(self.tokenizer,entry.adaptive.turn_args(settings,thinking))
            after=new.inputs(self.tokenizer,new.select(settings))
            self.assertEqual(before[:3],after[:3])
            torch.testing.assert_close(before[3]['input_ids'],after[3]['input_ids'])
            self.assertEqual(before[4],after[4])

    def test_on_budget_and_truncated_output(self):
        settings=self.settings();ep=probe.new_episode(self.game,settings)
        ep.hints.active=dict(text='CPU hint',reference_index=0);ep.hints.remaining=10
        selected=ep.select(settings)
        self.assertEqual((selected.max_new_tokens,selected.context_limit),(4192,8032))
        ep.inputs(self.tokenizer,selected)
        result=ep.react_to_output(ep.game,'unfinished reasoning',truncated=True)
        self.assertTrue(result['thinking'])
        self.assertTrue(result['parse_error'])
        self.assertEqual(result['adaptive_reasoning']['max_new_tokens'],4192)
        self.assertEqual(result['adaptive_reasoning']['trigger_reason'],'new_hint')
        self.assertEqual(result['adaptive_reasoning']['failure_streak_after'],0)
        self.assertFalse(ep.reasoning_controller.thinking)

    def run_cpu(self,policy='base',interrupt=False):
        model=nn.Linear(2,2);weights=copy.deepcopy(model.state_dict());calls=[]
        model.generation_config=SimpleNamespace(eos_token_id=[self.tokenizer.eos_token_id])
        def generate(**kw):
            if interrupt and len(calls)==52:raise KeyboardInterrupt('CPU fixture')
            cap=kw['generation_config'].max_new_tokens;calls.append(cap)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            text='Review hint.</think>Action: memo()' if cap==4192 else 'bad'
            response=self.tokenizer.encode(text,add_special_tokens=False)+[self.tokenizer.eos_token_id]
            return torch.cat([kw['input_ids'],torch.tensor([response])],dim=1)
        model.generate=Mock(side_effect=generate)
        with tempfile.TemporaryDirectory() as temp,contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,{'SLURM_JOB_ID':'CPU_FIXTURE'}))
            for key,value in [('is_available',True),('get_device_name','CPU fixture'),('max_memory_allocated',0),('max_memory_reserved',0)]:
                stack.enter_context(patch.object(torch.cuda,key,return_value=value))
            stack.enter_context(patch.object(entry.runner,'load_text_model',return_value=(model,{})))
            for obj,key in [(torch.optim,'AdamW'),(entry.followup.trainer,'update_policy'),(entry.followup.trainer,'policy_stats')]:
                stack.enter_context(patch.object(obj,key,side_effect=AssertionError('학습 호출')))
            if policy=='032':
                attach=stack.enter_context(patch.object(entry.followup.trainer,'attach_lora',return_value=(model,['fixture'])))
                restore=stack.enter_context(patch.object(entry.followup,'restore_adapter'))
            else:
                stack.enter_context(patch.object(entry.followup.trainer,'attach_lora',side_effect=AssertionError('원본에 LoRA 생성')))
            stack.enter_context(cpu_fixture.cpu_device())
            args=['--policy',policy,'--eval_turns','52','--log_dir',temp]
            if interrupt:
                with self.assertRaises(SystemExit) as caught:entry.main(args)
                self.assertEqual(caught.exception.code,130)
            else:entry.main(args)
            if policy=='032':attach.assert_called_once();restore.assert_called_once_with(model,entry.mixed.DEFAULT_POLICY)
            root=next(Path(temp).iterdir())
            summary=json.loads((root/'summary.json').read_text())
            manifest=json.loads((root/'manifest.json').read_text())
            rows=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
            self.assertEqual(summary['training_updates'],0)
            self.assertEqual(manifest['adaptive_reasoning']['trigger'],'first_exposure_of_each_hint')
            self.assertEqual(summary['adapter_loaded'],policy=='032')
            for k,v in weights.items():torch.testing.assert_close(v,model.state_dict()[k],rtol=0,atol=0)
        return summary,rows,calls

    def test_real_collector_hint_and_no_training(self):
        for policy in ('base','032'):
            with self.subTest(policy=policy):
                summary,rows,calls=self.run_cpu(policy)
                self.assertEqual(summary['reason'],'completed')
                self.assertEqual(calls,([256]*50+[4192,256])*2)
                steps=[r for r in rows if r['event']=='step']
                self.assertEqual(steps[50]['action'],'memo()')
                self.assertEqual(steps[50]['reward'],0.)
                self.assertTrue(steps[50]['adaptive_reasoning']['new_hint_exposure'])
                self.assertFalse(steps[51]['thinking'])
                self.assertEqual([s['reasoning_on_turns'] for s in summary['evaluations']],[1,1])

    def test_interruption_keeps_completed_seed(self):
        summary,rows,_=self.run_cpu(interrupt=True)
        self.assertEqual(summary['reason'],'interrupted')
        self.assertEqual(len(summary['evaluations']),1)
        self.assertEqual(rows[-1]['event'],'end')

    def test_check_both_policies_without_weights(self):
        for policy in ('032','base'):
            with tempfile.TemporaryDirectory() as temp,patch.object(entry.runner,'load_text_model',side_effect=AssertionError('GPU가중치 로드')),contextlib.redirect_stdout(io.StringIO()):
                entry.main(['--check','--policy',policy,'--log_dir',temp])
                result=json.loads((next(Path(temp).iterdir())/'preflight.json').read_text())
                self.assertFalse(result['gpu_used'])
                self.assertEqual(result['adaptive_inputs']['on']['max_new_tokens'],4192)
                self.assertEqual(result['adaptive_inputs']['off']['max_new_tokens'],256)


if __name__=='__main__':unittest.main()
