"""문자열 표기·미실행 오류·수집기 기록·평가 전용 호환성의 CPU 회귀 검사."""

import contextlib
import copy
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import escape_input_protocol as protocol
from escape_loop_reward import world_signature
import train_escape_ppo_qwen35_9b_followup as followup
from escape_checkpoint_qwen35_9b import validate_parent
import test_escape_9b_followup as followup_tests


class InputProtocolTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = followup.AutoTokenizer.from_pretrained(followup.goal.verified_snapshot(), local_files_only=True)
        cls.game_path = followup.runner.REPO_DIR/'data/game1-1-easy.yaml'
        cls.args = followup.parse_args(['--check', '--reward_mode', 'repeat', '--eval_checkpoint', 'unused',
                                       '--input_protocol', protocol.PROTOCOL])

    def episode(self):
        return followup.new_episode(self.game_path, self.args)

    def test_quotes_case_digits_and_inner_content(self):
        for source, expected in [('input("Ab001", 1)', 'input(Ab001, 1)'),
                                 ("input('Ab001', 1)", 'input(Ab001, 1)'),
                                 ('input(Ab001,1)', 'input(Ab001, 1)'),
                                 ('input("A B", 1)', 'input(A B, 1)'),
                                 ('input("O\'Neil", 1)', "input(O'Neil, 1)"),
                                 ('click(1)', 'click(1)')]:
            with self.subTest(source=source):
                self.assertEqual(protocol.normalize_action(source), expected)

    def test_malformed_output_does_not_execute_or_change_world(self):
        episode = self.episode()
        episode.inputs(self.tokenizer, self.args)
        initial = world_signature(episode.game)
        outputs = ['input("Ab001, 1)', "input('Ab001\", 1)", 'input(""Ab001"", 1)',
                   'input("", 1)', 'input( , 1)', 'input(" Ab001", 1)',
                   'input("Ab001 ", 1)', 'input("A\\\"B", 1)',
                   'input("A,B", 1)', 'input("AB", 1)\nmove(1)', 'input("AB", x)']
        with patch.object(episode.game, 'react', side_effect=AssertionError('잘못된 문법이 실행됨')):
            for output in outputs:
                with self.subTest(output=output):
                    result = episode.react_to_output(episode.game, output)
                    self.assertEqual(result['action_outcome'], 'format_error')
                    self.assertIsNone(result['executed_action'])
                    self.assertIsNone(result['action'])
                    scored = episode.tracker.score(episode.game, result)
                    self.assertEqual(scored['reward'], -.05)
                    self.assertFalse(scored['repeat_detected'])
        self.assertEqual(world_signature(episode.game), initial)

    def test_truncated_and_thinking_boundaries_remain_strict(self):
        episode = self.episode()
        with patch.object(episode.game, 'react', side_effect=AssertionError('미완성 출력 실행')):
            for text, options in [('input("AB", 1)', {'truncated': True}),
                                  ('<think>input("AB", 1)', {'thinking': True}),
                                  ('<think>x</think>input("AB", 1)', {})]:
                self.assertEqual(episode.react_to_output(episode.game, text, **options)['error_type'], 'format_error')

    def test_same_wrong_string_shares_repeat_count_and_preserves_case(self):
        episode = self.episode()
        episode.game.current_scene = 'toolbox close-up'
        episode.inputs(self.tokenizer, self.args)
        keys = []
        with contextlib.redirect_stdout(io.StringIO()):
            for index, text in enumerate(['AB001', '"AB001"', "'AB001'"]):
                episode.game.describe()
                result = episode.react_to_output(episode.game, f'input({text}, 1)')
                self.assertEqual(result['action_outcome'], 'no_effect')
                self.assertEqual(result['action'], 'input(AB001, 1)')
                scored = episode.tracker.score(episode.game, result)
                keys.append(scored['repeat_key_sha256'])
                self.assertEqual(scored['repeat_count'], index+1)
                self.assertEqual(scored['reward'], -.01 if index == 2 else 0.)
            episode.game.describe()
            result = episode.react_to_output(episode.game, 'input("ab001", 1)')
            self.assertEqual(episode.tracker.score(episode.game, result)['repeat_count'], 1)
        self.assertEqual(len(set(keys)), 1)

    def test_prompt_only_adds_rule_and_applies_budget(self):
        args = copy.copy(self.args)
        args.input_protocol = 'legacy'
        old = followup.new_episode(self.game_path, args).inputs(self.tokenizer, args)
        episode = self.episode()
        new = episode.inputs(self.tokenizer, self.args)
        self.assertEqual(new[1][0]['content'].replace(protocol.INPUT_RULE, ''), old[1][0]['content'])
        self.assertEqual(protocol.input_instruction().replace(protocol.INPUT_RULE, ''), protocol.memo_instruction())
        args.context_limit = new[3]['input_ids'].shape[1] + args.max_new_tokens
        episode.history = [dict(feedback='past observation '*300) for _ in range(3)]
        prepared = episode.inputs(self.tokenizer, args)
        self.assertEqual(prepared[4], 3)
        self.assertLessEqual(prepared[3]['input_ids'].shape[1]+args.max_new_tokens, args.context_limit)
        self.assertEqual(episode.tracker.repeat.information_resets, 1)

    def test_memo_still_zero_reward_and_target_errors_remain(self):
        episode = self.episode()
        episode.inputs(self.tokenizer, self.args)
        initial = world_signature(episode.game)
        result = episode.react_to_output(episode.game, 'ACTION: MeMo()')
        self.assertEqual(result['executed_action'], 'memo()')
        self.assertEqual(episode.tracker.score(episode.game, result)['reward'], 0.)
        self.assertEqual(world_signature(episode.game), initial)
        with contextlib.redirect_stdout(io.StringIO()):
            result = episode.react_to_output(episode.game, 'input("AB", 999)')
        self.assertEqual(result['error_type'], 'target_error')

    def test_collector_logs_raw_and_executed_and_counts_one_turn(self):
        episode = self.episode()
        episode.game.current_scene = 'toolbox close-up'
        original_inputs = episode.inputs
        class CPUInputs(dict):
            def to(self, device):
                return self
        def inputs(*args):
            observation, messages, prompt, batch, dropped = original_inputs(*args)
            return observation, messages, prompt, CPUInputs(batch), dropped
        text = 'Action: INPUT("AB001", 1)'
        eos = self.tokenizer.eos_token_id
        response = self.tokenizer.encode(text, add_special_tokens=False)+[eos]
        model = Mock()
        model.generate.side_effect = lambda **kw: torch.cat([kw['input_ids'], torch.tensor([response])], dim=1)
        events = []
        with patch.object(episode, 'inputs', side_effect=inputs), contextlib.redirect_stdout(io.StringIO()):
            followup.trainer.collect_turn(model, None, self.tokenizer,
                SimpleNamespace(eos_token_id=[eos], max_new_tokens=256), episode, self.args,
                lambda event, **fields: events.append(dict(event=event, **fields)), 'checkpoint_eval', 202)
        row = next(row for row in events if row['event'] == 'step')
        self.assertEqual(row['output_without_eos'], text)
        self.assertEqual(row['raw_action'], 'INPUT("AB001", 1)')
        self.assertEqual(row['executed_action'], 'input(AB001, 1)')
        self.assertEqual(row['final_answer'], text)
        self.assertTrue(row['action_normalized'])
        self.assertEqual(episode.history[-1]['action'], 'input(AB001, 1)')
        self.assertEqual(episode.turn, 1)

    def test_cli_rejects_normalized_training(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [[], ['--resume', 'unused'], ['--init_policy', 'unused']]:
                with self.assertRaises(SystemExit):
                    followup.parse_args(['--check', '--input_protocol', protocol.PROTOCOL, *flags])

    def test_transition_rejects_other_changes(self):
        run = followup.goal.LOG_ROOT/'ppo_followup/20261125_130522_59566bfb'
        previous = json.loads((run/'manifest.json').read_text())
        current = copy.deepcopy(previous)
        current.update(instruction=protocol.input_instruction(), input_protocol=protocol.PROTOCOL)
        current['settings']['input_protocol'] = protocol.PROTOCOL
        current['source_sha256']['src/escape_input_protocol.py'] = 'new'
        validate_parent(previous, current, 'evaluate')
        for mode in ['resume', 'policy']:
            with self.assertRaises(ValueError):
                validate_parent(previous, current, mode)
        for path, value in [(('instruction',), 'different prompt'),
                            (('settings', 'eval_seeds'), [999]),
                            (('reward', 'repeat_penalty'), -.02),
                            (('source_sha256', 'src/escape_repeat_reward.py'), 'different'),
                            (('source_sha256', 'EscapeBench/data/game1-1-easy.yaml'), 'different')]:
            changed = copy.deepcopy(current)
            target = changed
            for key in path[:-1]:
                target = target[key]
            target[path[-1]] = value
            with self.subTest(path=path), self.assertRaises(ValueError):
                validate_parent(previous, changed, 'evaluate')

    def test_normalized_main_evaluates_without_updates(self):
        original = followup.parse_args
        def revised(argv=None):
            return original([*argv, '--input_protocol', protocol.PROTOCOL])
        # 기존 CPU 모형 실행 검증에 새 에피소드 경로를 연결한다.
        with patch.object(followup, 'parse_args', side_effect=revised):
            followup_tests.FollowupTests().run_stub('evaluate')


if __name__ == '__main__':
    unittest.main()
