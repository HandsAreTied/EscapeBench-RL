"""DeepSeek 파서·환경 경계·토크나이저·로그를 GPU 없이 검증한다."""

import contextlib
import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace
from unittest.mock import patch

import torch
from transformers import AutoTokenizer
from huggingface_hub import snapshot_download

import play_escape_deepseek as runner


class ActionTests(unittest.TestCase):
    def test_only_final_action_is_selected(self):
        for prefix in ('', '<think>\n'):
            with self.subTest(prefix=prefix):
                parsed = runner.parse_action(prefix + 'Maybe move(99), or click(2).'
                                             '\n</think>\nAction: click(1)')
                self.assertEqual(parsed['action'], 'click(1)')
                self.assertIsNone(parsed['parse_error'])
        self.assertEqual(runner.parse_action('Reason.</think>craft(1, 2)')['action'], 'craft(1, 2)')

    def test_command_case_normalization_preserves_arguments(self):
        commands = {
            'Click(1)': 'click(1)',
            'MOVE(4)': 'move(4)',
            'ApPlY(1, 2)': 'apply(1, 2)',
            'CRAFT(2, 1)': 'craft(2, 1)',
            'InPuT("AbC-123", 2)': 'input("AbC-123", 2)',
        }
        for command, expected in commands.items():
            with self.subTest(command=command):
                final = 'Action: ' + command
                output = 'Consider MOVE(999).\n</think>\n' + final
                parsed = runner.parse_action(output)
                self.assertEqual(parsed['action'], expected)
                self.assertEqual(parsed['final_answer'], final)
                self.assertIsNone(parsed['parse_error'])
                truncated = runner.parse_action(output, truncated=True)
                self.assertIsNone(truncated['action'])
                self.assertEqual(truncated['parse_error'], 'generation_truncated')
        for invalid in ['Click(1)\nAction: MOVE(2)', 'MOVE(SCENE_NUMBER=3)',
                        'Apply(BAG_TOOL_NUMBER, BAG_TOOL_NUMBER)', 'UNKNOWN(1)']:
            with self.subTest(invalid=invalid):
                parsed = runner.parse_action('Reason.</think>Action: ' + invalid)
                self.assertIsNone(parsed['action'])
                self.assertEqual(parsed['parse_error'], 'invalid_final_action')

    def test_ambiguous_and_incomplete_answers_never_execute(self):
        outputs = [
            'Action: click(1)',
            'Still thinking about click(1)',
            'Reason.</think>Action: click(1)\nAction: move(2)',
            'Reason.</think>click(1); move(2)',
            'Reason.</think>Action: click(1) because it seems useful',
            'Reason.</think>```\nclick(1)\n```',
            'Reason.</think>click(1)</think>move(2)',
            '<think><think>Reason.</think>click(1)',
            'Reason.</think>',
        ]
        for output in outputs:
            with self.subTest(output=output):
                game = SimpleNamespace(current_scene='room', react=lambda _: self.fail('react called'))
                runner.global_vars.reset_global_vars()
                result = runner.react_to_output(game, output)
                self.assertFalse(result['format_valid'])
                self.assertEqual(result['key_steps_delta'], 0)
        parsed = runner.parse_action('Reason.</think>Action: click(1)', truncated=True)
        self.assertIsNone(parsed['action'])
        self.assertEqual(parsed['parse_error'], 'generation_truncated')

    def test_real_environment_matches_direct_actions(self):
        path = str(runner.REPO_DIR / 'data/game1-1-easy.yaml')
        actions = ['click(1)', 'move(999)', 'craft(1, 2)', 'input(no, 2)']
        runner.global_vars.reset_global_vars()
        direct = runner.Graph(path, use_index=True)
        expected = []
        with contextlib.redirect_stdout(io.StringIO()):
            for action in actions:
                obs = direct.describe()
                feedback = direct.react(action)
                expected.append((obs, feedback, direct.current_scene,
                                 runner.global_vars.count.key_steps,
                                 runner.global_vars.count.tool_collected))
        runner.global_vars.reset_global_vars()
        game = runner.Graph(path, use_index=True)
        with contextlib.redirect_stdout(io.StringIO()):
            for action, reference in zip(actions, expected):
                observation = game.describe()
                result = runner.react_to_output(game, 'Do not execute click(999).\n</think>Action: ' + action)
                self.assertEqual((observation, result['feedback'], result['scene_after'],
                                  result['key_steps'], result['tools_collected']), reference)


class TokenizerAndRunnerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.path = snapshot_download(repo_id=runner.MODEL_ID, revision=runner.REVISION,
                                     cache_dir=runner.CACHE_DIR, local_files_only=True)
        cls.tokenizer = AutoTokenizer.from_pretrained(cls.path, local_files_only=True)

    def test_prompt_and_history_trimming(self):
        observation = 'CURRENT_OBSERVATION_MUST_REMAIN'
        args = (self.tokenizer, observation, [], 10, 8192, 64)
        messages, prompt, inputs, dropped = runner.prepare_inputs(*args)
        self.assertEqual([m['role'] for m in messages], ['user'])
        self.assertTrue(prompt.endswith('<think>\n'))
        self.assertFalse(prompt.endswith('<think>\\n'))
        base_tokens = inputs['input_ids'].shape[1]
        history = [{'action': 'click(1)', 'feedback': 'old ' * 500},
                   {'action': 'move(2)', 'feedback': 'newest'}]
        messages, prompt, inputs, dropped = runner.prepare_inputs(
            self.tokenizer, observation, history, 10, base_tokens + 160, 64)
        self.assertEqual(dropped, 1)
        self.assertIn('newest', messages[0]['content'])
        self.assertNotIn('old old', messages[0]['content'])
        self.assertIn(observation, prompt)
        self.assertIn(runner.USER_INSTRUCTION, prompt)
        self.assertLessEqual(inputs['input_ids'].shape[1] + 64, base_tokens + 160)
        with self.assertRaises(ValueError):
            runner.prepare_inputs(self.tokenizer, observation, [], 10, base_tokens + 63, 64)

    def test_slurm_guard_precedes_model_load(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit) as result:
                runner.parse_args([])
            self.assertEqual(result.exception.code, 2)

    def test_mock_generation_records_truncation_and_final_action(self):
        # 실제 가중치나 CUDA 연산 없이 생성 결과만 주입해 main 경로를 검증한다.
        tok = self.tokenizer
        eos = tok.eos_token_id
        responses = [[tok.encode('x', add_special_tokens=False)[0]] * 64,
                     tok.encode('Consider move(999).\n</think>\nAction: Click(1)',
                                add_special_tokens=False) + [eos]]
        self.assertLess(len(responses[1]), 64)
        class FakeModel:
            generation_config = SimpleNamespace(eos_token_id=eos)
            def to(self, device):
                return self
            def eval(self):
                return self
            def generate(self, input_ids, **kwargs):
                return torch.cat((input_ids, torch.tensor([responses.pop(0)])), dim=1)
        with tempfile.TemporaryDirectory() as log_dir:
            with patch.dict(os.environ, {'SLURM_JOB_ID': 'cpu_mock'}), \
                 patch.object(runner.AutoModelForCausalLM, 'from_pretrained', return_value=FakeModel()), \
                 patch.object(torch.cuda, 'is_available', return_value=True), \
                 patch.object(torch.cuda, 'get_device_name', return_value='CPU mock'), \
                 patch.object(torch, 'manual_seed'), \
                 patch.object(torch.Tensor, 'to', lambda self, *args, **kwargs: self), \
                 contextlib.redirect_stdout(io.StringIO()):
                runner.main(['--max_turns', '2', '--max_new_tokens', '64', '--log_dir', log_dir])
            logs = list(Path(log_dir).glob('*.jsonl'))
            self.assertEqual(len(logs), 1)
            records = [json.loads(line) for line in logs[0].read_text().splitlines()]
            self.assertEqual([r['event'] for r in records],
                             ['start', 'generation_config', 'step', 'step', 'end'])
            first, second = records[2:4]
            self.assertTrue(first['generation_truncated'])
            self.assertIsNone(first['action'])
            self.assertEqual(first['scene_before'], first['scene_after'])
            self.assertEqual(second['action'], 'click(1)')
            self.assertTrue(second['stopped_on_eos'])
            self.assertFalse(second['generation_truncated'])
            self.assertIn('Consider move(999)', second['reasoning'])
            self.assertEqual(records[-1]['truncated_turns'], 1)
            self.assertEqual(records[-1]['reason'], 'max_turns')
            self.assertEqual(records[0]['model_revision'], runner.REVISION)


if __name__ == '__main__':
    unittest.main()
