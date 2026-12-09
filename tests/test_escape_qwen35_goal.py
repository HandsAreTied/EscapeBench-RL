"""탈출 시도의 턴 확대·단일 게임 유지·실제 성공 종료를 CPU에서 검증한다."""

import contextlib
import io
import hashlib
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import play_escape_qwen35_goal as goal


class GoalTests(unittest.TestCase):
    def test_base_memo_main_records_actual_policy_and_keeps_settings(self):
        from escape_observation_memo import MemoEpisode, memo_instruction
        base = torch.nn.Linear(3, 2)
        generation = SimpleNamespace(to_dict=lambda: {})
        with tempfile.TemporaryDirectory() as directory, contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ, {'SLURM_JOB_ID': 'cpu_test'}))
            stack.enter_context(patch.object(goal.torch.cuda, 'is_available', return_value=True))
            stack.enter_context(patch.object(goal.torch.cuda, 'get_device_name', return_value='CPU_TEST_ONLY'))
            stack.enter_context(patch.object(goal.torch.cuda, 'max_memory_allocated', return_value=0))
            stack.enter_context(patch.object(goal, 'snapshot_download', return_value='unused_cpu_stub'))
            stack.enter_context(patch.object(goal.AutoTokenizer, 'from_pretrained', return_value=Mock()))
            stack.enter_context(patch.object(goal.runner, 'load_text_model', return_value=(base, {})))
            stack.enter_context(patch.object(goal.runner, 'make_generation_config', return_value=generation))
            stack.enter_context(patch.object(goal.trainer, 'attach_lora', side_effect=AssertionError('LoRA 연결')))
            stack.enter_context(patch.object(goal, 'restore_adapter', side_effect=AssertionError('어댑터 복원')))
            evaluate = stack.enter_context(patch.object(goal.trainer, 'evaluate',
                return_value=[dict(actual_escape=False, turns=2048)]))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            goal.main(['--base_model', '--memo', '--allow_prompt_change', '--log_dir', directory])
            root = next(Path(directory).iterdir())
            manifest = json.loads((root/'manifest.json').read_text())
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual(manifest['instruction'], memo_instruction())
            self.assertEqual(manifest['policy_kind'], 'base_model')
            self.assertFalse(manifest['policy_origin']['adapter_loaded'])
            self.assertIsNone(manifest['policy_origin']['checkpoint'])
            self.assertIn('comparison_reference', manifest)
            self.assertEqual(summary['training_updates'], 0)
            self.assertEqual(evaluate.call_args.kwargs['episode_factory'], MemoEpisode)
            self.assertIs(evaluate.call_args.args[0], base)
            settings = evaluate.call_args.args[4]
            self.assertEqual((settings.eval_turns, settings.eval_seeds), (2048, [202]))
            self.assertEqual((settings.hint_stuck_turns, settings.hint_window_turns), (50, 10))
            with (root/'events.jsonl').open() as stream:
                ready = next(json.loads(line) for line in stream if '"event": "policy_ready"' in line)
            self.assertEqual(ready['lora_parameter_count'], 0)
            self.assertEqual(ready['trainable_parameters'], 0)

    def test_base_policy_never_attaches_or_restores_lora(self):
        base = torch.nn.Linear(3, 2)
        before = {k: v.clone() for k, v in base.state_dict().items()}
        with patch.object(goal.trainer, 'attach_lora', side_effect=AssertionError('LoRA 연결')), \
             patch.object(goal, 'restore_adapter', side_effect=AssertionError('어댑터 복원')):
            model, targets = goal.prepare_inference_policy(base, SimpleNamespace(lora_rank=8),
                                                           goal.DEFAULT_CHECKPOINT, True)
        self.assertIs(model, base)
        self.assertEqual(targets, [])
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))
        for key, value in before.items():
            self.assertTrue(torch.equal(value, model.state_dict()[key]))
        base.peft_config = {}
        with self.assertRaisesRegex(ValueError, '이미 연결'):
            goal.prepare_inference_policy(base, SimpleNamespace(), goal.DEFAULT_CHECKPOINT, True)

    def test_lora_policy_still_restores_checkpoint(self):
        base, wrapped = torch.nn.Linear(3, 2), torch.nn.Linear(3, 2)
        with patch.object(goal.trainer, 'attach_lora', return_value=(wrapped, ['q_proj'])) as attach, \
             patch.object(goal, 'restore_adapter') as restore:
            model, targets = goal.prepare_inference_policy(base, SimpleNamespace(lora_rank=8),
                                                           goal.DEFAULT_CHECKPOINT)
        attach.assert_called_once_with(base, 8)
        restore.assert_called_once_with(wrapped, goal.DEFAULT_CHECKPOINT)
        self.assertIs(model, wrapped)
        self.assertEqual(targets, ['q_proj'])
        self.assertFalse(model.training)
        self.assertTrue(all(not p.requires_grad for p in model.parameters()))

    def test_prompt_comparison_checks_real_parent_without_loading_model(self):
        parent = json.loads((goal.DEFAULT_CHECKPOINT.parent / 'manifest.json').read_text())
        manifest = dict(parent, instruction=goal.runner.USER_INSTRUCTION,
                        source_sha256=dict(parent['source_sha256']))
        for name in manifest['source_sha256']:
            if name.startswith('EscapeBench/') or name in ('play_escape_qwen35.py', 'play_escape_deepseek.py'):
                manifest['source_sha256'][name] = hashlib.sha256(
                    (goal.runner.PROJECT_DIR / name).read_bytes()).hexdigest()
        with self.assertRaisesRegex(ValueError, '불일치'):
            goal.policy_origin_for_inference(goal.DEFAULT_CHECKPOINT, manifest)
        origin = goal.policy_origin_for_inference(goal.DEFAULT_CHECKPOINT, manifest, True)
        self.assertEqual(origin['prompt_comparison']['changed'],
                         manifest['instruction'] != parent['instruction'])
        self.assertTrue(origin['prompt_comparison']['non_prompt_runner_ast_equal'])
        self.assertEqual(manifest['instruction'], goal.runner.USER_INSTRUCTION)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / 'play_escape_qwen35.py'
            path.write_text((goal.runner.PROJECT_DIR / path.name).read_text() + '\nEXTRA_CHANGE = 1\n')
            manifest['source_sha256'][path.name] = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(goal.runner, 'PROJECT_DIR', Path(directory)):
                with self.assertRaisesRegex(ValueError, '프롬프트 외'):
                    goal.policy_origin_for_inference(goal.DEFAULT_CHECKPOINT, manifest, True)

    def test_settings_keep_policy_generation_and_expand_one_episode(self):
        previous = dict(memory=10, context_limit=4096, max_new_tokens=256, temperature=.7,
                        episode_turns=512, hint_stuck_turns=50, hint_window_turns=10,
                        segment_reset_end=True)
        args = SimpleNamespace(seed=202, max_turns=2048, smoke=False)
        settings = goal.rollout_settings(previous, args)
        self.assertEqual(settings.eval_turns, 2048)
        self.assertEqual(settings.episode_turns, 0)
        self.assertEqual(settings.eval_seeds, [202])
        self.assertEqual((settings.hint_stuck_turns, settings.hint_window_turns), (50, 10))
        self.assertEqual((settings.max_new_tokens, settings.context_limit), (256, 4096))
        self.assertEqual(previous['episode_turns'], 512)

    def test_evaluation_crosses_old_512_limit_without_reset(self):
        args = SimpleNamespace(eval_seeds=[202], eval_turns=520, eval_hints=True,
                               hint_stuck_turns=50, hint_window_turns=10)
        episodes = []
        def collect(model, head, tokenizer, generation, episode, *unused):
            episodes.append(episode)
            episode.turn += 1
        game = goal.runner.REPO_DIR / 'data/game1-1-easy.yaml'
        with patch.object(goal.trainer, 'collect_turn', side_effect=collect):
            result = goal.trainer.evaluate(None, None, None, None, args, Mock(), game, 'goal')
        self.assertEqual(result[0]['turns'], 520)
        self.assertTrue(all(e is episodes[0] for e in episodes))

    def test_real_escape_stops_early(self):
        args = SimpleNamespace(eval_seeds=[202], eval_turns=2048, eval_hints=True,
                               hint_stuck_turns=50, hint_window_turns=10)
        def collect(model, head, tokenizer, generation, episode, *unused):
            episode.turn += 1
            if episode.turn == 3:
                episode.game.scenes['living room'].items['right door to the exit']['item'].interactable = False
        game = goal.runner.REPO_DIR / 'data/game1-1-easy.yaml'
        with patch.object(goal.trainer, 'collect_turn', side_effect=collect):
            result = goal.trainer.evaluate(None, None, None, None, args, Mock(), game, 'goal')
        self.assertEqual(result[0]['turns'], 3)
        self.assertTrue(result[0]['actual_escape'])

    def test_slurm_guard_and_cli(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                goal.parse_args([])
        with patch.dict(os.environ, {'SLURM_JOB_ID': 'cpu_test'}):
            args = goal.parse_args([])
            self.assertEqual((args.max_turns, args.seed), (2048, 202))
            self.assertFalse(args.base_model)
            args = goal.parse_args(['--base_model', '--memo', '--allow_prompt_change'])
            self.assertTrue(args.base_model and args.memo)


if __name__ == '__main__':
    unittest.main()
