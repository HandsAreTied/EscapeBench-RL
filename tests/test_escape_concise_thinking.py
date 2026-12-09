"""프롬프트만 변경하는 평가의 입력·생성·체크포인트 보호 검증."""

import contextlib
import copy
import io
import json
import unittest
from unittest.mock import patch

import escape_concise_thinking as concise
import escape_thinking_eval as thinking
import train_escape_ppo_qwen35_9b_followup as followup
from escape_checkpoint_qwen35_9b import validate_parent
import test_escape_thinking_eval as fixtures
import test_escape_9b_followup as main_fixtures


class ConciseTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.ThinkingTests.setUpClass.__func__(cls)
        cls.flags += ['--concise_thinking', '--eval_turns', '64']
        cls.args = followup.parse_args(cls.flags)

    def episode(self):
        return followup.new_episode(self.game, self.args)

    def metadata(self):
        previous, current = fixtures.ThinkingTests.metadata(self)
        current['instruction'] = concise.concise_instruction()
        current['settings'].update(concise_thinking=True, eval_turns=64)
        current['source_sha256']['src/escape_concise_thinking.py'] = followup.goal.sha256(
            followup.goal.WORKSPACE/'src/escape_concise_thinking.py')
        return previous, current

    def test_only_instruction_changes_with_real_template(self):
        baseline = thinking.ThinkingRepeatMemoEpisode(self.game).inputs(self.tokenizer, self.args)
        episode = self.episode()
        actual = episode.inputs(self.tokenizer, self.args)
        self.assertEqual(actual[2].replace(concise.concise_instruction(), thinking.thinking_instruction()), baseline[2])
        self.assertTrue(actual[2].endswith('<think>\n'))
        self.assertNotIn('</think>', concise.concise_instruction())
        self.assertEqual((self.args.max_new_tokens, self.args.context_limit), (2048, 5888))
        episode.history = [dict(feedback='past observation '*300) for _ in range(10)]
        trimmed = episode.inputs(self.tokenizer, self.args)
        self.assertGreater(trimmed[4], 0)
        self.assertLessEqual(trimmed[3]['input_ids'].shape[1], 3840)
        self.assertEqual(episode.tracker.repeat.information_resets, 1)

    def test_cli_rejects_training_and_split_generation(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [['--check', '--concise_thinking'],
                          ['--check', '--concise_thinking', '--thinking', '--resume', 'unused'],
                          self.flags+['--thinking_budget','256','--action_budget','64'],
                          self.flags+['--smoke']]:
                with self.assertRaises(SystemExit): followup.parse_args(flags)

    def test_parent_protects_every_other_setting(self):
        previous, current = self.metadata()
        validate_parent(previous, current, 'evaluate')
        for mode in ['resume','policy']:
            with self.assertRaises(ValueError): validate_parent(previous, current, mode)
        for key, value in [('thinking',False), ('max_new_tokens',256), ('context_limit',4096),
                           ('temperature',1.), ('eval_seeds',[101]), ('thinking_budget',256),
                           ('action_budget',64), ('concise_thinking',False)]:
            other=copy.deepcopy(current);other['settings'][key]=value
            with self.subTest(key=key), self.assertRaises(ValueError): validate_parent(previous,other,'evaluate')
        other=copy.deepcopy(current);other['instruction']+=' changed'
        with self.assertRaises(ValueError): validate_parent(previous,other,'evaluate')
        other=copy.deepcopy(current);other['generation_protocol']='unexpected'
        with self.assertRaises(ValueError): validate_parent(previous,other,'evaluate')

    def test_comparison_pins_1045_policy_parser_and_generation(self):
        _,current=self.metadata()
        previous=json.loads((concise.REFERENCE_RUN/'manifest.json').read_text())
        result=concise.read_comparison(current,previous['policy_origin'])
        self.assertEqual(result['thinking_reference']['eval_turns'],64)
        self.assertEqual(result['reasoning_prompt'],concise.MODE)
        other=copy.deepcopy(current);other['settings']['max_new_tokens']=256
        with self.assertRaises(ValueError):concise.read_comparison(other,previous['policy_origin'])
        current['source_sha256']['src/escape_thinking_eval.py']='changed'
        with self.assertRaises(ValueError):concise.read_comparison(current,previous['policy_origin'])

    def test_only_final_action_executes_once(self):
        fixtures.ThinkingTests.test_only_final_command_executes_once_and_preserves_reasoning(self)

    def test_malformed_or_truncated_output_never_executes(self):
        fixtures.ThinkingTests.test_bad_boundaries_multiple_commands_and_truncation_never_execute(self)

    def test_memo_keeps_zero_reward(self):
        fixtures.ThinkingTests.test_optional_open_tag_and_final_memo(self)

    def test_quoted_input_keeps_repeat_semantics(self):
        fixtures.ThinkingTests.test_final_quoted_input_retains_repeat_semantics(self)

    def test_collector_single_generation_one_turn_no_reasoning_in_history(self):
        fixtures.ThinkingTests.test_collector_one_turn_logs_reasoning_but_history_only_final(self)

    def test_main_freezes_policy_and_uses_original_evaluator(self):
        original=followup.parse_args
        def revised(argv):
            return original([a for a in argv if a!='--smoke']+
                ['--input_protocol','quoted_input_v1','--thinking','--concise_thinking','--eval_turns','64'])
        with patch.object(followup,'parse_args',side_effect=revised), \
             patch.object(concise,'read_comparison',return_value={'cpu_stub':True}) as comparison, \
             patch.object(followup.budget_eval,'evaluate',side_effect=AssertionError('분리 생성 사용')):
            main_fixtures.FollowupTests().run_stub('evaluate')
        self.assertEqual(comparison.call_args.args[0]['instruction'],concise.concise_instruction())


if __name__=='__main__': unittest.main()
