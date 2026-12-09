"""Thinking 경계·최종 명령·메모·실제 수집기와 비교 조건의 CPU 검증."""

import contextlib
import copy
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import escape_thinking_eval as thinking
from escape_input_protocol import PROTOCOL, InputRepeatMemoEpisode, input_instruction
from escape_loop_reward import world_signature
from escape_checkpoint_qwen35_9b import validate_parent
import train_escape_ppo_qwen35_9b_followup as followup
import test_escape_9b_followup as fixtures


class ThinkingTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer = followup.AutoTokenizer.from_pretrained(followup.goal.verified_snapshot(), local_files_only=True)
        cls.game = followup.runner.REPO_DIR/'data/game1-1-easy.yaml'
        cls.flags = ['--check', '--eval_checkpoint', 'unused', '--input_protocol', PROTOCOL,
                     '--reward_mode', 'repeat', '--thinking']
        cls.args = followup.parse_args(cls.flags)

    def episode(self):
        return followup.new_episode(self.game, self.args)

    def test_cli_evaluation_only_and_same_input_budget(self):
        self.assertEqual(self.args.max_new_tokens, 2048)
        self.assertEqual(self.args.context_limit-self.args.max_new_tokens, 3840)
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [['--check','--thinking'], ['--check','--thinking','--resume','unused'],
                          ['--check','--thinking','--eval_checkpoint','unused'], self.flags+['--smoke']]:
                with self.assertRaises(SystemExit):
                    followup.parse_args(flags)

    def test_real_template_and_prompt_change(self):
        baseline = InputRepeatMemoEpisode(self.game).inputs(self.tokenizer, self.args)
        episode = self.episode()
        prepared = episode.inputs(self.tokenizer, self.args)
        self.assertEqual(prepared[1][0]['content'].replace(thinking.THINKING_RULE,''), baseline[1][0]['content'])
        self.assertTrue(prepared[2].endswith('<think>\n'))
        self.assertFalse(prepared[2].endswith('<think>\n\n</think>\n\n'))
        episode.history = [dict(feedback='past observation '*300) for _ in range(10)]
        prepared = episode.inputs(self.tokenizer, self.args)
        self.assertGreater(prepared[4], 0)
        self.assertLessEqual(prepared[3]['input_ids'].shape[1], 3840)
        self.assertEqual(episode.tracker.repeat.information_resets, 1)

    def test_only_final_command_executes_once_and_preserves_reasoning(self):
        episode = self.episode()
        episode.inputs(self.tokenizer, self.args)
        with patch.object(episode.game, 'react', wraps=episode.game.react) as react, contextlib.redirect_stdout(io.StringIO()):
            result = episode.react_to_output(episode.game, 'Consider input("AB", 1), then move(2).\n</think>\nAction: click(1)')
        react.assert_called_once_with('click(1)')
        self.assertEqual(result['reasoning'], 'Consider input("AB", 1), then move(2).')
        self.assertEqual(result['final_answer'], 'Action: click(1)')
        self.assertTrue(result['thinking'])

    def test_bad_boundaries_multiple_commands_and_truncation_never_execute(self):
        episode = self.episode()
        episode.inputs(self.tokenizer, self.args)
        initial = world_signature(episode.game)
        cases = [('Action: click(1)', False), ('reasoning', False),
                 ('</think>Action: click(1)</think>',False), ('nested <think>x</think>Action: click(1)',False),
                 ('</think>Action: click(1)\nAction: move(2)',False),
                 ('</think>Explanation\nAction: click(1)',False), ('</think>',False),
                 ('reasoning</think>Action: click(1)',True)]
        with patch.object(episode.game, 'react', side_effect=AssertionError('미완성/다중 행동 실행')):
            for output, truncated in cases:
                with self.subTest(output=output):
                    result = episode.react_to_output(episode.game, output, truncated=truncated)
                    self.assertEqual(result['action_outcome'],'format_error')
                    self.assertIsNone(result['executed_action'])
                    self.assertEqual(episode.tracker.score(episode.game,result)['reward'], -.05)
        self.assertEqual(world_signature(episode.game),initial)

    def test_optional_open_tag_and_final_memo(self):
        episode = self.episode()
        episode.inputs(self.tokenizer, self.args)
        initial = world_signature(episode.game)
        with patch.object(episode.game,'react',side_effect=AssertionError('memo가 환경을 실행함')):
            result=episode.react_to_output(episode.game,'<think>Review observations.</think>\nAction: memo()')
        self.assertEqual(result['action_outcome'],'memo')
        self.assertEqual(result['reasoning'],'Review observations.')
        self.assertEqual(episode.tracker.score(episode.game,result)['reward'],0.)
        self.assertEqual(world_signature(episode.game),initial)

    def test_final_quoted_input_retains_repeat_semantics(self):
        episode=self.episode()
        episode.game.current_scene='toolbox close-up'
        episode.inputs(self.tokenizer,self.args)
        keys=[]
        with contextlib.redirect_stdout(io.StringIO()):
            for n,text in enumerate(['AB001','"AB001"',"'AB001'"]):
                episode.game.describe()
                result=episode.react_to_output(episode.game,f'try a code</think>Action: input({text}, 1)')
                self.assertEqual(result['executed_action'],'input(AB001, 1)')
                score=episode.tracker.score(episode.game,result)
                keys.append(score['repeat_key_sha256'])
                self.assertEqual(score['repeat_count'],n+1)
                self.assertEqual(score['reward'],-.01 if n==2 else 0.)
        self.assertEqual(len(set(keys)),1)

    def test_recorded_correct_reasoning_with_explicit_boundary_opens_safe(self):
        with (thinking.REFERENCE_RUN/'events.jsonl').open() as stream:
            row=next(r for line in stream if (r:=json.loads(line))['event']=='step' and r['turn']==1907)
        reasoning,marker,action=row['output_without_eos'].rpartition('\n\nAction:')
        self.assertTrue(marker)
        episode=self.episode()
        episode.game.current_scene='left cabinet close-up'
        episode.inputs(self.tokenizer,self.args)
        with contextlib.redirect_stdout(io.StringIO()):
            result=episode.react_to_output(episode.game,reasoning+'</think>\nAction:'+action)
        self.assertEqual(result['action_outcome'],'progress')
        self.assertEqual(result['executed_action'],'input(4713, 1)')
        self.assertIn('opened the safe',result['feedback'])

    def test_collector_one_turn_logs_reasoning_but_history_only_final(self):
        episode=self.episode()
        original=episode.inputs
        class CPUInputs(dict):
            def to(self,device):return self
        def inputs(*args):
            obs,msgs,prompt,batch,dropped=original(*args)
            return obs,msgs,prompt,CPUInputs(batch),dropped
        text='PRIVATE_REASONING_MARKER: inspect before moving.</think>\nAction: click(1)'
        eos=self.tokenizer.eos_token_id
        response=self.tokenizer.encode(text,add_special_tokens=False)+[eos]
        model=Mock()
        model.generate.side_effect=lambda **kw:torch.cat([kw['input_ids'],torch.tensor([response])],dim=1)
        events=[]
        with patch.object(episode,'inputs',side_effect=inputs),contextlib.redirect_stdout(io.StringIO()):
            followup.trainer.collect_turn(model,None,self.tokenizer,
                SimpleNamespace(eos_token_id=[eos],max_new_tokens=2048),episode,self.args,
                lambda event,**fields:events.append(dict(event=event,**fields)),'checkpoint_eval',202)
        row=next(row for row in events if row['event']=='step')
        self.assertEqual(row['output_without_eos'],text)
        self.assertIn('PRIVATE_REASONING_MARKER',row['reasoning'])
        self.assertEqual(row['generated_tokens'],len(response))
        self.assertEqual(row['raw_action'],'click(1)')
        self.assertEqual(episode.turn,1)
        self.assertNotIn('PRIVATE_REASONING_MARKER',str(episode.history))
        self.assertNotIn('PRIVATE_REASONING_MARKER',original(self.tokenizer,self.args)[1][0]['content'])

    def metadata(self):
        previous=json.loads((followup.goal.LOG_ROOT/'ppo_followup/20261125_130522_59566bfb/manifest.json').read_text())
        current=copy.deepcopy(previous)
        current.update(thinking=True,input_protocol=PROTOCOL,instruction=thinking.thinking_instruction())
        current['settings'].update(thinking=True,input_protocol=PROTOCOL,max_new_tokens=2048,context_limit=5888)
        for name in ['src/escape_thinking_eval.py','src/escape_input_protocol.py']:
            current['source_sha256'][name]=followup.goal.sha256(followup.goal.WORKSPACE/name)
        return previous,current

    def test_parent_checks_only_explicit_thinking_differences_allowed(self):
        previous,current=self.metadata()
        validate_parent(previous,current,'evaluate')
        current['settings']['eval_turns']=64
        validate_parent(previous,current,'evaluate')
        for mode in ['resume','policy']:
            with self.assertRaises(ValueError):validate_parent(previous,current,mode)
        for key,value in [('max_new_tokens',4096),('context_limit',8192),('temperature',1.),
                          ('eval_turns',2049),('eval_seeds',[101]),('thinking',False)]:
            other=copy.deepcopy(current);other['settings'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_parent(previous,other,'evaluate')
        for key,value in [('instruction','different'),('thinking',False)]:
            other=copy.deepcopy(current);other[key]=value
            with self.assertRaises(ValueError):validate_parent(previous,other,'evaluate')

    def test_comparison_requires_same_policy_and_normalizer(self):
        _,current=self.metadata()
        baseline=json.loads((thinking.REFERENCE_RUN/'manifest.json').read_text())
        origin=baseline['policy_origin']
        self.assertTrue(thinking.read_comparison(current,origin)['same_checkpoint'])
        with self.assertRaises(ValueError):thinking.read_comparison(current,dict(origin,sha256={}))
        current['source_sha256']['src/escape_input_protocol.py']='changed'
        with self.assertRaises(ValueError):thinking.read_comparison(current,origin)

    def test_main_thinking_eval_frozen_no_optimizer_updates(self):
        original=followup.parse_args
        def revised(argv):
            return original([a for a in argv if a!='--smoke']+['--input_protocol',PROTOCOL,'--thinking'])
        with patch.object(followup,'parse_args',side_effect=revised), \
             patch.object(thinking,'read_comparison',return_value={'cpu_stub':True}) as comparison:
            fixtures.FollowupTests().run_stub('evaluate')
        self.assertTrue(comparison.call_args.args[0]['thinking'])


if __name__=='__main__':unittest.main()
