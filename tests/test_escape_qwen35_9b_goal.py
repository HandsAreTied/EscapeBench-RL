"""9B 원본 동결·비교조건·실제 초기 관찰·기록/중단 경로를 CPU에서 검증한다."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import play_escape_qwen35_9b_goal as goal


class NineBGoalTests(unittest.TestCase):
    def test_default_settings_preserve_reference_evaluation(self):
        reference = goal.read_reference()
        args = goal.parse_args(['--check'])
        actual = vars(goal.evaluation_settings(reference, args))
        self.assertEqual(actual, {key: reference['settings'][key] for key in goal.EVAL_KEYS})
        self.assertEqual(actual['eval_seeds'], [202])
        self.assertEqual(actual['eval_turns'], 2048)
        self.assertNotIn('init_policy', actual)

    def test_changed_shared_source_is_rejected(self):
        original = goal.sha256
        def changed(path):
            return 'changed' if path.name == 'escape_rewards.py' else original(path)
        with patch.object(goal, 'sha256', side_effect=changed):
            with self.assertRaisesRegex(ValueError, 'escape_rewards.py'):
                goal.read_reference()

    def test_changed_reference_and_instruction_are_rejected(self):
        with patch.object(goal, 'REFERENCE_SHA256', 'changed'):
            with self.assertRaisesRegex(ValueError, 'manifest'):
                goal.read_reference()
        with patch.object(goal, 'memo_instruction', return_value='changed'):
            with self.assertRaisesRegex(ValueError, '지시문'):
                goal.read_reference()

    def test_snapshot_rejects_wrong_revision(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'verification.json'
            data = json.loads(goal.VERIFICATION.read_text())
            data['revision'] = 'wrong_model'
            path.write_text(json.dumps(data))
            with patch.object(goal, 'VERIFICATION', path):
                with self.assertRaisesRegex(ValueError, 'revision'):
                    goal.verified_snapshot()

    def test_real_tokenizer_initial_prompt_matches_4b_without_loading_weights(self):
        reference = goal.read_reference()
        args = goal.parse_args(['--check'])
        with patch.object(goal.runner, 'load_text_model', side_effect=AssertionError('모델 로딩 금지')):
            result = goal.cpu_check(reference, goal.evaluation_settings(reference, args),
                                    goal.verified_snapshot())
        self.assertTrue(result['initial_prompt_matches'])
        self.assertFalse(result['gpu_used'])
        self.assertLessEqual(result['input_tokens']+256,4096)

    def test_freeze_preserves_original_weights_and_rejects_adapter(self):
        base = torch.nn.Linear(3,2)
        weights = base.weight.detach().clone()
        self.assertIs(goal.freeze_base_model(base), base)
        torch.testing.assert_close(base.weight, weights)
        self.assertFalse(any(p.requires_grad for p in base.parameters()))
        self.assertFalse(base.training)
        base.peft_config = {}
        with self.assertRaisesRegex(ValueError, 'LoRA'):
            goal.freeze_base_model(base)

    def test_cli_blocks_gpu_outside_slurm_and_invalid_limits(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            for arguments in ([], ['--check','--max_turns','0'], ['--check','--seed','-1']):
                with self.assertRaises(SystemExit) as caught:
                    goal.parse_args(arguments)
                self.assertEqual(caught.exception.code,2)
            self.assertTrue(goal.parse_args(['--check']).check)

    def exercise_main(self, reason, extra_args=()):
        base = torch.nn.Linear(3,2)
        generation = SimpleNamespace(to_dict=lambda: {'max_new_tokens':256,'temperature':.7})
        observed = {}
        def evaluate(model, head, tokenizer, gen, settings, log, game, phase, *, episode_factory):
            self.assertIs(model,base)
            self.assertIsNone(head)
            self.assertIs(episode_factory,goal.MemoEpisode)
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            observed['settings']=vars(settings)
            log('step',turn=0,key_steps=0,tools_collected=0,actual_escape=False,action='memo()')
            if reason=='error':raise RuntimeError('synthetic_failure')
            if reason=='interrupted':raise KeyboardInterrupt()
            return [dict(actual_escape=reason=='escaped', turns=1, key_steps=24 if reason=='escaped' else 0)]
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,{'SLURM_JOB_ID':'CPU_STUB_ONLY'}))
            stack.enter_context(patch.object(goal.torch.cuda,'is_available',return_value=True))
            stack.enter_context(patch.object(goal.torch.cuda,'get_device_name',return_value='CPU_STUB'))
            stack.enter_context(patch.object(goal.torch.cuda,'max_memory_allocated',return_value=0))
            stack.enter_context(patch.object(goal.torch.cuda,'max_memory_reserved',return_value=0))
            stack.enter_context(patch.object(goal.AutoTokenizer,'from_pretrained',return_value=Mock()))
            loader=stack.enter_context(patch.object(goal.runner,'load_text_model',return_value=(base,{})))
            stack.enter_context(patch.object(goal.runner,'make_generation_config',return_value=generation))
            stack.enter_context(patch.object(goal.trainer,'attach_lora',side_effect=AssertionError('LoRA 금지')))
            stack.enter_context(patch.object(goal.trainer,'evaluate',side_effect=evaluate))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            args=['--log_dir',directory,*extra_args]
            if reason=='error':
                with self.assertRaisesRegex(RuntimeError,'synthetic_failure'):goal.main(args)
            elif reason=='interrupted':
                with self.assertRaises(SystemExit) as caught:goal.main(args)
                self.assertEqual(caught.exception.code,130)
            else:goal.main(args)
            loader.assert_called_once_with(goal.verified_snapshot())
            root=next(Path(directory).iterdir())
            manifest=json.loads((root/'manifest.json').read_text())
            summary=json.loads((root/'summary.json').read_text())
            events=[json.loads(line) for line in (root/'events.jsonl').read_text().splitlines()]
            self.assertEqual(manifest['model'],'Qwen/Qwen3.5-9B')
            self.assertEqual(manifest['instruction'],goal.read_reference()['instruction'])
            self.assertFalse(manifest['policy_origin']['adapter_loaded'])
            self.assertIsNone(manifest['policy_origin']['checkpoint'])
            self.assertEqual(summary['training_updates'],0)
            self.assertEqual(summary['reason'],reason)
            self.assertEqual(summary['last_step']['action'],'memo()')
            self.assertEqual(events[-1]['event'],'end')
            self.assertTrue((root/'source/src/play_escape_qwen35_9b_goal.py').is_file())
            self.assertTrue((root/'source/scripts/run_escape_qwen35_9b_goal.sh').is_file())
            self.assertTrue((root/'reference_manifest.json').is_file())
            self.assertTrue((root/'model_verification.json').is_file())
            self.assertEqual(manifest['settings'],observed['settings'])
            self.assertEqual(goal.runner.MODEL_ID,'Qwen/Qwen3.5-4B')
            return manifest,summary

    def test_main_records_turn_limit_and_9b_provenance(self):
        manifest,_=self.exercise_main('turn_limit')
        self.assertTrue(manifest['comparison_reference']['settings_match'])

    def test_main_records_success_and_setting_overrides(self):
        manifest,_=self.exercise_main('escaped',['--max_turns','3','--seed','203'])
        self.assertFalse(manifest['comparison_reference']['settings_match'])
        self.assertEqual(manifest['settings']['eval_seeds'],[203])

    def test_main_preserves_last_step_on_error_and_interrupt(self):
        for reason in ('error','interrupted'):
            with self.subTest(reason=reason):
                _,summary=self.exercise_main(reason)
                self.assertEqual(summary['results'],[])


if __name__=='__main__':
    unittest.main()
