"""Qwen3.5의 추론 경계·실제 템플릿·환경 전달을 CPU에서 확인한다."""

import contextlib
import io
import os
import unittest
from types import SimpleNamespace
from unittest.mock import patch

from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import play_escape_qwen35 as runner


class ActionTests(unittest.TestCase):
    def test_non_thinking_command_case_preserves_input(self):
        parsed = runner.parse_action('ACTION: InPuT(AbC-123, 2)')
        self.assertEqual(parsed['action'], 'input(AbC-123, 2)')
        self.assertIsNone(parsed['parse_error'])

    def test_only_final_action_after_reasoning(self):
        parsed = runner.parse_action('Maybe move(999).\n</think>\nAction: Click(1)', thinking=True)
        self.assertEqual(parsed['action'], 'click(1)')
        self.assertIn('move(999)', parsed['reasoning'])
        self.assertIsNone(runner.parse_action('Action: click(1)', thinking=True)['action'])

    def test_ambiguous_or_truncated_output_never_executes(self):
        invalid = ['click(1)\nmove(2)', 'Action:\nclick(1)', 'click(1); move(2)',
                   '```click(1)```', 'click(1) because it is useful',
                   '<think>click(1)</think>move(2)', 'apply(BAG_TOOL_NUMBER, 2)']
        for output in invalid:
            with self.subTest(output=output):
                self.assertIsNone(runner.parse_action(output)['action'])
        for thinking, output in [(False, 'Action: click(1)'),
                                 (True, 'Reason.</think>Action: click(1)')]:
            parsed = runner.parse_action(output, truncated=True, thinking=thinking)
            self.assertIsNone(parsed['action'])
            self.assertEqual(parsed['parse_error'], 'generation_truncated')

    def test_environment_matches_direct_action_and_format_error_is_noop(self):
        path = str(runner.REPO_DIR / 'data/game1-1-easy.yaml')
        with contextlib.redirect_stdout(io.StringIO()):
            runner.global_vars.reset_global_vars()
            direct = runner.Graph(path, use_index=True)
            direct.describe()
            expected = direct.react('click(1)')
            expected_state = (direct.current_scene, runner.global_vars.count.key_steps,
                              runner.global_vars.count.tool_collected)
            runner.global_vars.reset_global_vars()
            game = runner.Graph(path, use_index=True)
            game.describe()
            result = runner.react_to_output(game, 'Action: Click(1)')
            self.assertEqual(result['feedback'], expected)
            self.assertEqual((result['scene_after'], result['key_steps'], result['tools_collected']),
                             expected_state)
            self.assertFalse(result['actual_escape'])
            with patch.object(game, 'react', side_effect=AssertionError('invalid action executed')):
                result = runner.react_to_output(game, 'click(1)\nmove(2)')
            self.assertEqual(result['error_type'], 'format_error')


class TemplateTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.model_path = snapshot_download(runner.MODEL_ID, revision=runner.REVISION,
                                          cache_dir=runner.CACHE_DIR, local_files_only=True)
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.model_path, local_files_only=True)

    def test_real_template_modes_and_history_trimming(self):
        observation = 'CURRENT_OBSERVATION_MUST_REMAIN'
        for thinking in (False, True):
            with self.subTest(thinking=thinking):
                _, prompt, inputs, _ = runner.prepare_inputs(
                    self.tokenizer, observation, [], 10, 8192, 64, thinking)
                suffix = '<think>\n' if thinking else '<think>\n\n</think>\n\n'
                self.assertTrue(prompt.endswith(suffix))
                budget = inputs['input_ids'].shape[1] + 192
                history = [dict(action='click(1)', feedback='OLD_HISTORY_MARKER ' * 2000),
                           dict(action='move(2)', feedback='NEW_HISTORY_MARKER')]
                messages, prompt, inputs, dropped = runner.prepare_inputs(
                    self.tokenizer, observation, history, 10, budget, 64, thinking)
                self.assertEqual(dropped, 1)
                self.assertNotIn('OLD_HISTORY_MARKER', prompt)
                self.assertIn('NEW_HISTORY_MARKER', prompt)
                self.assertIn(observation, prompt)
                self.assertIn(runner.USER_INSTRUCTION, messages[0]['content'])
                self.assertLessEqual(inputs['input_ids'].shape[1] + 64, budget)
        with self.assertRaises(ValueError):
            runner.prepare_inputs(self.tokenizer, observation, [], 10, 65, 64)

    def test_checkpoint_missing_weights_are_rejected_before_cuda(self):
        fake_model = SimpleNamespace(to=lambda _: self.fail('incomplete model moved to CUDA'))
        with patch.object(runner.Qwen3_5ForCausalLM, 'from_pretrained',
                          return_value=(fake_model, {'missing_keys': ['model.layers.0.weight']})):
            with self.assertRaisesRegex(RuntimeError, 'Text checkpoint loading failed'):
                runner.load_text_model(self.model_path)

    def test_cpu_dry_run_does_not_load_weights(self):
        with patch.object(runner, 'load_text_model', side_effect=AssertionError('model loaded')), \
             contextlib.redirect_stdout(io.StringIO()) as output:
            runner.main(['--dry_run'])
        self.assertIn('"training": false', output.getvalue())

    def test_qwen_chat_end_is_eos_even_when_model_only_has_endoftext(self):
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=248044))
        generation = runner.make_generation_config(self.tokenizer, model, {'max_new_tokens': 256})
        self.assertIn(248044, generation.eos_token_id)
        self.assertIn(248046, generation.eos_token_id)
        # job 273 첫 응답의 실제 토큰. im_end에서 생성이 멈춰야 한다.
        recorded_tokens = [2432, 25, 4066, 7, 16, 8, 248046, 198, 248044]
        boundary = next(i for i, token in enumerate(recorded_tokens)
                        if token in generation.eos_token_id)
        self.assertEqual(boundary, 6)
        decoded = runner.decode_response(self.tokenizer, recorded_tokens[:boundary + 1], generation)
        self.assertEqual(decoded['output_without_eos'], 'Action: click(1)')
        self.assertEqual(decoded['stop_token_id'], 248046)
        self.assertEqual(runner.parse_action(decoded['output_without_eos'])['action'], 'click(1)')

    def test_terminal_token_removal_preserves_thinking_and_rejects_multiple_actions(self):
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=[248044, 248046]))
        generation = runner.make_generation_config(self.tokenizer, model, {'max_new_tokens': 256})
        for eos in generation.eos_token_id:
            text = 'Maybe move(999).\n</think>\nAction: Click(1)'
            tokens = self.tokenizer.encode(text, add_special_tokens=False) + [eos]
            decoded = runner.decode_response(self.tokenizer, tokens, generation)
            parsed = runner.parse_action(decoded['output_without_eos'], thinking=True)
            self.assertEqual(parsed['action'], 'click(1)')
            self.assertIn('move(999)', parsed['reasoning'])
        tokens = self.tokenizer.encode('click(1)\nmove(2)', add_special_tokens=False) + [248046]
        decoded = runner.decode_response(self.tokenizer, tokens, generation)
        self.assertIsNone(runner.parse_action(decoded['output_without_eos'])['action'])

    def test_token_limit_is_truncation_unless_terminal_token_is_present(self):
        tokens = self.tokenizer.encode('Action: click(1)', add_special_tokens=False)
        model = SimpleNamespace(generation_config=SimpleNamespace(eos_token_id=248044))
        generation = runner.make_generation_config(self.tokenizer, model,
                                                   {'max_new_tokens': len(tokens)})
        decoded = runner.decode_response(self.tokenizer, tokens, generation)
        self.assertTrue(decoded['generation_truncated'])
        generation.max_new_tokens = len(tokens) + 1
        decoded = runner.decode_response(self.tokenizer, tokens + [248046], generation)
        self.assertFalse(decoded['generation_truncated'])
        self.assertTrue(decoded['stopped_on_eos'])


class GuardTests(unittest.TestCase):
    def test_gpu_requires_slurm(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                runner.parse_args([])
            self.assertFalse(runner.parse_args(['--dry_run']).thinking)
            self.assertEqual(runner.parse_args(['--dry_run', '--thinking']).max_new_tokens, 2048)


if __name__ == '__main__':
    unittest.main()
