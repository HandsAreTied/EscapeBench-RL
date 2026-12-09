"""템플릿 구성의 지침 보존·평가 연결·기존 경로 보호 검증."""

import contextlib
import copy
import io
import json
import unittest
from unittest.mock import patch

import escape_structured_prompt as structured
import escape_concise_thinking as concise
import train_escape_ppo_qwen35_9b_followup as followup
from escape_checkpoint_qwen35_9b import validate_parent
import test_escape_concise_thinking as fixtures
import test_escape_thinking_eval as thinking_fixtures
import test_escape_9b_followup as main_fixtures


class StructuredTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        fixtures.ConciseTests.setUpClass.__func__(cls)
        cls.flags += ['--structured_prompt']
        cls.args=followup.parse_args(cls.flags)

    def episode(self):
        return followup.new_episode(self.game,self.args)

    def metadata(self):
        previous,current=fixtures.ConciseTests.metadata(self)
        current['instruction']=structured.structured_instruction()
        current['settings']['structured_prompt']=True
        name='src/escape_structured_prompt.py'
        current['source_sha256'][name]=followup.goal.sha256(followup.goal.WORKSPACE/name)
        return previous,current

    def test_template_preserves_all_previous_instructions(self):
        original=concise.concise_instruction()
        actual=structured.structured_instruction()
        for line in original.splitlines():
            if not line.strip() or line=='Available commands:':continue
            if line.startswith(('click(','move(','apply(','input(','craft(','memo(')):
                command,desc=line.split(': ',1)
                self.assertIn(f'| `{command}` | {desc} |',actual)
            else:self.assertIn(line,actual)
        self.assertEqual(sum(line.startswith('| `') for line in actual.splitlines()),6)
        self.assertEqual(actual.count('## '),5)
        self.assertNotIn('500',actual)
        self.assertNotIn('</think>',actual)

    def test_actual_input_changes_only_instruction_and_preserves_budget(self):
        baseline=concise.ConciseRepeatMemoEpisode(self.game).inputs(self.tokenizer,self.args)
        episode=self.episode();actual=episode.inputs(self.tokenizer,self.args)
        self.assertEqual(actual[2].replace(structured.structured_instruction(),concise.concise_instruction()),baseline[2])
        self.assertTrue(actual[2].endswith('<think>\n'))
        self.assertEqual((self.args.max_new_tokens,self.args.context_limit),(2048,5888))
        episode.history=[dict(feedback='past observation '*300) for _ in range(10)]
        trimmed=episode.inputs(self.tokenizer,self.args)
        self.assertGreater(trimmed[4],0)
        self.assertLessEqual(trimmed[3]['input_ids'].shape[1],3840)

    def test_cli_and_checkpoint_reject_unapproved_changes(self):
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [['--check','--structured_prompt'],
                          self.flags+['--thinking_budget','256','--action_budget','64'],
                          self.flags+['--smoke']]:
                with self.assertRaises(SystemExit):followup.parse_args(flags)
        previous,current=self.metadata();validate_parent(previous,current,'evaluate')
        for mode in ['resume','policy']:
            with self.assertRaises(ValueError):validate_parent(previous,current,mode)
        for key,value in [('structured_prompt',False),('concise_thinking',False),('thinking',False),
                          ('temperature',1.),('max_new_tokens',256),('action_budget',64)]:
            other=copy.deepcopy(current);other['settings'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_parent(previous,other,'evaluate')
        current['instruction']+=' changed'
        with self.assertRaises(ValueError):validate_parent(previous,current,'evaluate')

    def test_comparison_pins_job1093_and_previous_prompt_source(self):
        _,current=self.metadata()
        previous=json.loads((structured.REFERENCE_RUN/'manifest.json').read_text())
        result=structured.read_comparison(current,previous['policy_origin'])
        self.assertEqual(result['concise_reference']['eval_turns'],64)
        self.assertEqual(result['reasoning_prompt'],structured.MODE)
        current['source_sha256']['src/escape_concise_thinking.py']='changed'
        with self.assertRaises(ValueError):structured.read_comparison(current,previous['policy_origin'])

    def test_only_final_action_executes_once(self):
        thinking_fixtures.ThinkingTests.test_only_final_command_executes_once_and_preserves_reasoning(self)

    def test_malformed_output_never_executes(self):
        thinking_fixtures.ThinkingTests.test_bad_boundaries_multiple_commands_and_truncation_never_execute(self)

    def test_memo_keeps_zero_reward(self):
        thinking_fixtures.ThinkingTests.test_optional_open_tag_and_final_memo(self)

    def test_collector_keeps_one_turn_and_excludes_reasoning_from_history(self):
        thinking_fixtures.ThinkingTests.test_collector_one_turn_logs_reasoning_but_history_only_final(self)

    def test_main_uses_frozen_policy_and_original_evaluator(self):
        original=followup.parse_args
        def revised(argv):
            return original([a for a in argv if a!='--smoke']+['--input_protocol','quoted_input_v1',
                '--thinking','--concise_thinking','--structured_prompt','--eval_turns','64'])
        with patch.object(followup,'parse_args',side_effect=revised), \
             patch.object(structured,'read_comparison',return_value={'cpu_stub':True}) as comparison, \
             patch.object(followup.budget_eval,'evaluate',side_effect=AssertionError('분리 생성 사용')):
            main_fixtures.FollowupTests().run_stub('evaluate')
        self.assertEqual(comparison.call_args.args[0]['instruction'],structured.structured_instruction())


if __name__=='__main__':unittest.main()
