"""선택적 추론의 전환·파서·예산·로그와 실제 CPU 수집기 연결을 검증한다."""

import contextlib
import copy
import io
import json
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from transformers import GenerationConfig

import escape_adaptive_thinking as adaptive
import escape_structured_prompt as structured
import train_escape_ppo_qwen35_9b_followup as followup
from escape_checkpoint_qwen35_9b import validate_parent
from escape_loop_reward import world_signature
import test_escape_structured_prompt as metadata_fixture
import test_escape_9b_followup as main_fixture


class ControllerTests(unittest.TestCase):
    def test_three_failures_schedule_next_turn_and_on_always_resets(self):
        for on_error in (None,'generation_truncated','invalid_final_action'):
            c=adaptive.ReasoningController(3)
            for i in range(3):
                self.assertFalse(c.thinking)
                audit=c.finish(parse_error='invalid_final_action',action=None,feedback='No action was executed.')
                self.assertEqual(audit['failure_streak_after'],i+1)
            self.assertTrue(c.thinking)
            audit=c.finish(parse_error=on_error,action=None,feedback='Nothing happens')
            self.assertTrue(audit['thinking'])
            self.assertFalse(c.thinking)
            self.assertEqual(c.streak,0)

    def test_mixed_public_failures_count_without_hidden_progress(self):
        c=adaptive.ReasoningController(3)
        outcomes=[dict(parse_error='bad',action=None,feedback='No action was executed.'),
                  dict(parse_error=None,action='click(99)',feedback='Error raised during reaction: Invalid action.'),
                  dict(parse_error=None,action='input(000, 1)',feedback='Nothing happens. Try another input.')]
        self.assertEqual([c.finish(**row)['observed_failure'] for row in outcomes],
                         ['format_error','environment_error','no_effect'])
        self.assertTrue(c.thinking)

    def test_nonfailure_and_memo_reset_even_with_old_failure_text(self):
        for action,feedback in [('move(1)','Moved back.'),('click(1)','Collected a tool.'),
                                ('memo()','Earlier observation: Nothing happens'),('click(1)','Look at this clue.')]:
            c=adaptive.ReasoningController(3)
            c.finish(parse_error='bad',action=None,feedback='')
            c.finish(parse_error=None,action=action,feedback=feedback)
            self.assertEqual(c.streak,0)

    def test_threshold_bounds_and_configurable_trigger(self):
        for threshold in [0,101,None,True,1.5]:
            with self.assertRaises(ValueError):adaptive.ReasoningController(threshold)
        c=adaptive.ReasoningController(1)
        c.finish(parse_error=None,action='craft(1,2)',feedback='Nothing happens')
        self.assertTrue(c.thinking)


class AdaptiveTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer=followup.AutoTokenizer.from_pretrained(followup.goal.verified_snapshot(),local_files_only=True)
        cls.game=followup.runner.REPO_DIR/'data/game1-1-easy.yaml'
        cls.flags=['--check','--eval_checkpoint','unused','--reward_mode','repeat',
                   '--input_protocol','quoted_input_v1','--adaptive_thinking']
        cls.args=followup.parse_args(cls.flags)

    def episode(self,args=None):
        return followup.new_episode(self.game,args or self.args)

    def metadata(self):
        previous,current=metadata_fixture.StructuredTests.metadata(self)
        current['settings'].update(adaptive_thinking=True,reasoning_trigger=3)
        current.update(generation_protocol=adaptive.MODE,adaptive_reasoning=adaptive.policy_settings(3),
                       instruction_by_mode={'off':adaptive.instruction(False),'on':adaptive.instruction(True)})
        name='src/escape_adaptive_thinking.py'
        current['source_sha256'][name]=followup.goal.sha256(followup.goal.WORKSPACE/name)
        return previous,current

    def test_cli_evaluation_only_defaults_and_conflicts(self):
        self.assertEqual(self.args.reasoning_trigger,3)
        self.assertTrue(self.args.thinking and self.args.structured_prompt and self.args.concise_thinking)
        self.assertEqual(followup.parse_args(self.flags+['--reasoning_trigger','5']).reasoning_trigger,5)
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [['--check','--adaptive_thinking'],['--check','--reasoning_trigger','3'],
                          ['--check','--resume','unused','--adaptive_thinking'],self.flags+['--smoke'],
                          self.flags+['--thinking_budget','256','--action_budget','64'],
                          self.flags+['--reasoning_trigger','0']]:
                with self.assertRaises(SystemExit):followup.parse_args(flags)

    def test_real_both_templates_same_input_budget_and_rules(self):
        checks=adaptive.cpu_inputs(self.episode(),self.tokenizer,self.args)
        self.assertEqual(adaptive.instruction(True),structured.structured_instruction())
        self.assertNotIn('## Thinking rules',adaptive.instruction(False))
        for name in ['off','on']:
            self.assertEqual(checks[name]['context_limit']-checks[name]['max_new_tokens'],3840)
            self.assertLess(checks[name]['input_tokens'],3840)
        self.assertEqual(checks['off']['max_new_tokens'],256)
        self.assertEqual(checks['on']['max_new_tokens'],2048)
        self.assertNotEqual(checks['off']['prompt_sha256'],checks['on']['prompt_sha256'])
        self.assertEqual(self.args.max_new_tokens,2048)

    def test_history_trimming_and_mode_mismatch_rejected(self):
        ep=self.episode();ep.history=[dict(feedback='history '*500) for _ in range(10)]
        with self.assertRaises(ValueError):ep.inputs(self.tokenizer,self.args)
        prepared=ep.inputs(self.tokenizer,adaptive.turn_args(self.args,False))
        self.assertGreater(prepared[4],0)
        self.assertLessEqual(prepared[3]['input_ids'].shape[1],3840)

    def test_turn_parser_and_memo_follow_selected_mode(self):
        ep=self.episode();ep.reasoning_controller.streak=3
        ep.inputs(self.tokenizer,adaptive.turn_args(self.args,True))
        initial=world_signature(ep.game)
        with patch.object(ep.game,'react',side_effect=AssertionError('memo가환경을실행함')):
            result=ep.react_to_output(ep.game,'Consider click(1).</think>Action: memo()')
        self.assertEqual(result['reasoning'],'Consider click(1).')
        self.assertEqual(result['action_outcome'],'memo')
        self.assertEqual(ep.tracker.score(ep.game,result)['reward'],0.)
        self.assertEqual(world_signature(ep.game),initial)
        self.assertTrue(result['thinking']);self.assertFalse(result['adaptive_reasoning']['next_thinking'])
        with self.assertRaises(ValueError):ep.react_to_output(ep.game,'Action: click(1)')
        ep.turn+=1;ep.inputs(self.tokenizer,adaptive.turn_args(self.args,False))
        result=ep.react_to_output(ep.game,'reasoning</think>Action: click(1)')
        self.assertEqual(result['parse_error'],'unexpected_thinking_boundary')
        self.assertFalse(result['thinking'])

    def test_on_final_quoted_input_normalizes_and_repeat_reward_unchanged(self):
        ep=self.episode();ep.game.current_scene='toolbox close-up'
        with contextlib.redirect_stdout(io.StringIO()):
            for index in range(3):
                ep.reasoning_controller.streak=3
                ep.inputs(self.tokenizer,adaptive.turn_args(self.args,True))
                result=ep.react_to_output(ep.game,'Try a code.</think>Action: input("AB001", 1)')
                self.assertEqual(result['executed_action'],'input(AB001, 1)')
                score=ep.tracker.score(ep.game,result)
                self.assertEqual(score['repeat_count'],index+1)
                self.assertEqual(score['reward'],-.01 if index==2 else 0.)
                self.assertFalse(ep.reasoning_controller.thinking)
                ep.turn+=1

    def run_cpu_evaluation(self,texts,threshold=3,seeds=None):
        args=copy.copy(self.args);args.eval_turns=len(texts);args.reasoning_trigger=threshold
        if seeds is not None:args.eval_seeds=seeds
        model=nn.Linear(1,1).requires_grad_(False)
        calls=[];events=[];episodes=[]
        def generate(**kw):
            index=len(calls)%len(texts)
            text=texts[index]
            config=kw['generation_config']
            prompt=self.tokenizer.decode(kw['input_ids'][0],skip_special_tokens=False)
            calls.append(dict(budget=config.max_new_tokens,prompt=prompt))
            if isinstance(text,list):response=text
            else:response=self.tokenizer.encode(text,add_special_tokens=False)+[self.tokenizer.eos_token_id]
            self.assertLessEqual(len(response),config.max_new_tokens)
            return torch.cat([kw['input_ids'],torch.tensor([response])],dim=1)
        model.generate=Mock(side_effect=generate)
        original=adaptive.AdaptiveMixin.inputs
        class CPUInputs(dict):
            def to(self,device):return self
        def inputs(ep,tokenizer,selected):
            obs,messages,prompt,batch,dropped=original(ep,tokenizer,selected)
            return obs,messages,prompt,CPUInputs(batch),dropped
        factory=followup.episode_factory(args)
        def make(*a,**kw):
            ep=factory(*a,**kw);episodes.append(ep);return ep
        generation=GenerationConfig(max_new_tokens=2048,eos_token_id=[self.tokenizer.eos_token_id])
        with patch.object(adaptive.AdaptiveMixin,'inputs',inputs),contextlib.redirect_stdout(io.StringIO()):
            summaries=adaptive.evaluate(model,None,self.tokenizer,generation,args,
                lambda event,**fields:events.append(dict(event=event,**fields)),self.game,'checkpoint_eval',episode_factory=make)
        self.assertEqual(generation.max_new_tokens,2048)
        self.assertEqual(model.generate.call_count,len(texts)*len(args.eval_seeds))
        return calls,events,episodes,summaries

    def test_real_collector_switches_single_turn_resets_after_on_error(self):
        texts=['bad']*3+['PRIVATE_REASONING_MARKER without closing']+['bad']*3+[
            'PRIVATE_REASONING_MARKER: inspect.</think>Action: click(1)','Action: memo()']
        calls,events,eps,summaries=self.run_cpu_evaluation(texts)
        steps=[r for r in events if r['event']=='step']
        modes=[False,False,False,True,False,False,False,True,False]
        self.assertEqual([r['thinking'] for r in steps],modes)
        self.assertEqual([c['budget'] for c in calls],[2048 if v else 256 for v in modes])
        for c,active in zip(calls,modes):
            self.assertTrue(c['prompt'].endswith('<think>\n' if active else '<think>\n\n</think>\n\n'))
        self.assertEqual(steps[3]['parse_error'],'invalid_thinking_boundary')
        self.assertEqual(steps[3]['adaptive_reasoning']['failure_streak_after'],0)
        self.assertEqual(steps[7]['action'],'click(1)')
        self.assertEqual(steps[8]['reward'],0.)
        self.assertEqual(eps[0].turn,9)
        self.assertEqual(len(eps[0].history),9)
        self.assertNotIn('PRIVATE_REASONING_MARKER',str(eps[0].history))
        self.assertEqual(summaries[0]['reasoning_on_turns'],2)
        self.assertEqual(summaries[0]['reasoning_off_turns'],7)
        self.assertEqual(summaries[0]['turns'],9)

    def test_actual_decode_uses_off256_and_on2048_truncation_limits(self):
        token=self.tokenizer.encode(' word',add_special_tokens=False)[0]
        calls,events,eps,_=self.run_cpu_evaluation([[token]*256,[token]*2048,'Action: click(1)'],threshold=1)
        steps=[r for r in events if r['event']=='step']
        self.assertEqual([r['parse_error'] for r in steps],['generation_truncated','generation_truncated',None])
        self.assertEqual([r['thinking'] for r in steps],[False,True,False])
        self.assertEqual([r['generated_tokens'] for r in steps[:2]],[256,2048])
        self.assertEqual(eps[0].turn,3)

    def test_new_seed_resets_controller(self):
        _,events,_,summaries=self.run_cpu_evaluation(['bad','bad'],threshold=1,seeds=[202,203])
        steps=[r for r in events if r['event']=='step']
        self.assertEqual([r['thinking'] for r in steps],[False,True,False,True])
        self.assertEqual([s['reasoning_on_turns'] for s in summaries],[1,1])

    def test_parent_guards_and_comparison_stay_active(self):
        previous,current=self.metadata();validate_parent(previous,current,'evaluate')
        origin=json.loads((structured.REFERENCE_RUN/'manifest.json').read_text())['policy_origin']
        self.assertEqual(adaptive.read_comparison(current,origin)['adaptive_reasoning']['threshold'],3)
        for mode in ['resume','policy']:
            with self.assertRaises(ValueError):validate_parent(previous,current,mode)
        for key,value in [('adaptive_thinking',False),('reasoning_trigger',4),('max_new_tokens',256),
                          ('temperature',1.),('concise_thinking',False)]:
            other=copy.deepcopy(current);other['settings'][key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_parent(previous,other,'evaluate')
        for key,value in [('generation_protocol',None),('adaptive_reasoning',{}),('instruction_by_mode',{})]:
            other=copy.deepcopy(current);other[key]=value
            with self.subTest(key=key),self.assertRaises(ValueError):validate_parent(previous,other,'evaluate')

    def test_main_routes_frozen_evaluation_without_optimizer_updates(self):
        original=followup.parse_args
        def revised(argv):
            return original([a for a in argv if a!='--smoke']+
                ['--input_protocol','quoted_input_v1','--adaptive_thinking','--eval_turns','64'])
        def evaluate(model,*args,**kwargs):
            self.assertFalse(any(p.requires_grad for p in model.parameters()))
            return followup.trainer.evaluate(model,*args,**kwargs)
        with patch.object(followup,'parse_args',side_effect=revised), \
             patch.object(adaptive,'read_comparison',return_value={'cpu_stub':True}), \
             patch.object(adaptive,'evaluate',side_effect=evaluate) as evaluation:
            main_fixture.FollowupTests().run_stub('evaluate')
        evaluation.assert_called_once()

    def test_unfrozen_model_is_rejected(self):
        with self.assertRaises(ValueError):
            adaptive.evaluate(nn.Linear(1,1),None,None,None,self.args,None,self.game,'checkpoint_eval',
                              episode_factory=followup.episode_factory(self.args))


if __name__=='__main__':unittest.main()
