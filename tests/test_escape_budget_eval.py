"""분리 생성의 자연/강제 경계, 최종 잘림, 토큰 출처, 실제 CPU generate 연결을 검증한다."""

import contextlib
import copy
import io
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

import escape_budget_eval as budget
import escape_thinking_eval as thinking
from escape_checkpoint_qwen35_9b import validate_parent
import train_escape_ppo_qwen35_9b_followup as followup
import test_escape_9b_followup as followup_tests
import test_escape_thinking_eval as thinking_tests


class ScriptedModel(nn.Module):
    def __init__(self, responses):
        super().__init__()
        self.responses=list(responses)
        self.calls=[]

    def generate(self, *, input_ids, attention_mask, generation_config):
        self.calls.append(dict(input_ids=input_ids.clone(),mask=attention_mask.clone(),config=generation_config))
        return torch.cat([input_ids,input_ids.new_tensor([self.responses.pop(0)])],dim=1)


class BudgetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer=followup.AutoTokenizer.from_pretrained(followup.goal.verified_snapshot(),local_files_only=True)
        cls.boundaries=budget.tokenizer_boundaries(cls.tokenizer)
        cls.eos=cls.tokenizer.eos_token_id
        cls.game=followup.runner.REPO_DIR/'data/game1-1-easy.yaml'
        cls.flags=['--check','--eval_checkpoint','unused','--reward_mode','repeat',
                   '--input_protocol','quoted_input_v1','--thinking','--thinking_budget','256','--action_budget','64']
        cls.args=followup.parse_args(cls.flags)

    def config(self):
        return GenerationConfig(max_new_tokens=322,eos_token_id=[self.eos],pad_token_id=self.eos,
                                do_sample=False,use_cache=True)

    def encode(self,text):return self.tokenizer.encode(text,add_special_tokens=False)

    def generate(self,reasoning,final):
        model=ScriptedModel([reasoning,final])
        wrapper=budget.BudgetGenerator(model,self.tokenizer)
        inputs=torch.tensor([self.encode('A test <think>\n')])
        config=self.config()
        before=copy.deepcopy(config.to_dict())
        output=wrapper.generate(input_ids=inputs,generation_config=config)
        self.assertEqual(config.to_dict(),before)
        self.assertEqual(output.shape[1]-inputs.shape[1],wrapper.last_generation['assembled_response_tokens'])
        return model,wrapper,output

    def test_natural_boundary_stops_early_and_continues_same_context(self):
        reason=self.encode('Check the room.')+[self.boundaries['end']]
        final=self.encode('Action: click(1)')+[self.eos]
        model,wrapper,_=self.generate(reason,final)
        audit=wrapper.last_generation
        self.assertFalse(audit['forced_thinking_end'])
        self.assertEqual(audit['injected_token_ids'],[self.boundaries['separator']])
        self.assertEqual(audit['model_generated_tokens'],len(reason)+len(final))
        self.assertEqual(model.calls[0]['config'].max_new_tokens,256)
        self.assertEqual(model.calls[1]['config'].max_new_tokens,64)
        self.assertIn(self.eos,model.calls[0]['config'].suppress_tokens)
        self.assertEqual(model.calls[0]['config'].eos_token_id,[self.boundaries['end']])
        self.assertTrue(torch.all(model.calls[1]['mask']==1))
        self.assertEqual(model.calls[1]['input_ids'][0,-len(reason)-1:].tolist(),reason+[self.boundaries['separator']])

    def test_forced_boundary_injected_once_and_not_counted_as_model_output(self):
        reason=self.encode('x')*256
        final=self.encode('Action: move(2)')+[self.eos]
        _,wrapper,_=self.generate(reason,final)
        audit=wrapper.last_generation
        self.assertTrue(audit['forced_thinking_end'])
        self.assertEqual(audit['reasoning_content_tokens'],256)
        self.assertEqual(audit['injected_token_ids'],[self.boundaries['end'],self.boundaries['separator']])
        self.assertEqual(audit['assembled_response_tokens'],audit['model_generated_tokens']+2)

    def test_natural_end_at_exact_budget_not_duplicated(self):
        _,wrapper,_=self.generate(self.encode('x')*255+[self.boundaries['end']], [self.eos])
        self.assertFalse(wrapper.last_generation['forced_thinking_end'])
        self.assertEqual(wrapper.last_generation['reasoning_content_tokens'],255)

    def collect(self,reasoning,final,expected_action):
        generator=budget.BudgetGenerator(ScriptedModel([reasoning,final]),self.tokenizer)
        episode=followup.episode_factory(self.args)(self.game,generation_state=generator,
                    **followup.trainer.episode_reward_options(self.args))
        original=episode.inputs
        class CPUInputs(dict):
            def to(self,device):return self
        def inputs(*args):
            obs,msgs,prompt,batch,dropped=original(*args)
            return obs,msgs,prompt,CPUInputs(batch),dropped
        events=[]
        def log(event,**fields):events.append(dict(event=event,**generator.enrich_log(event,fields)))
        with patch.object(episode,'inputs',side_effect=inputs), \
             patch.object(episode.game,'react',wraps=episode.game.react) as react, \
             contextlib.redirect_stdout(io.StringIO()):
            followup.trainer.collect_turn(generator,None,self.tokenizer,self.config(),episode,self.args,log,
                                         'checkpoint_eval',202)
        if expected_action is None:react.assert_not_called()
        else:react.assert_called_once_with(expected_action)
        self.assertEqual(episode.turn,1)
        self.assertEqual(len(events),1)
        return episode,events[0]

    def test_collector_forced_reasoning_then_action_one_turn(self):
        episode,row=self.collect(self.encode('x')*256,self.encode('Action: click(1)')+[self.eos],'click(1)')
        self.assertEqual(row['action_outcome'],'progress')
        self.assertFalse(row['generation_truncated'])
        self.assertEqual(row['generated_tokens'],row['budget_generation']['model_generated_tokens'])
        self.assertEqual(len(row['response_token_ids']),row['generated_tokens']+2)
        self.assertTrue(row['budget_generation']['forced_thinking_end'])
        self.assertEqual(episode.history[-1]['action'],'click(1)')

    def test_short_reasoning_but_final_truncation_is_still_rejected(self):
        episode,row=self.collect(self.encode('x')+[self.boundaries['end']],self.encode('x')*64,None)
        self.assertLess(len(row['response_token_ids']),322)
        self.assertTrue(row['generation_truncated'])
        self.assertEqual(row['parse_error'],'generation_truncated')
        self.assertEqual(row['reward'],-.05)
        self.assertIsNone(episode.history[-1]['action'])

    def test_final_eos_at_last_token_is_not_truncated(self):
        _,wrapper,_=self.generate(self.encode('x')+[self.boundaries['end']],self.encode('x')*63+[self.eos])
        self.assertFalse(wrapper.last_generation['final_generation_truncated'])

    def test_memo_does_not_execute_environment_or_change_reward(self):
        episode,row=self.collect(self.encode('Review clues.')+[self.boundaries['end']],
                                 self.encode('Action: memo()')+[self.eos],None)
        self.assertEqual(row['action_outcome'],'memo')
        self.assertEqual(row['reward'],0.)
        self.assertEqual(episode.summary()['memo_queries'],1)

    def test_reasoning_command_is_never_executed(self):
        _,row=self.collect(self.encode('Action: move(2)')+[self.boundaries['end']],
                          self.encode('Action: click(1)')+[self.eos],'click(1)')
        self.assertIn('move(2)',row['reasoning'])
        self.assertEqual(row['executed_action'],'click(1)')

    def test_multiple_final_commands_are_rejected(self):
        _,row=self.collect(self.encode('x')+[self.boundaries['end']],
                          self.encode('Action: click(1)\nAction: move(2)')+[self.eos],None)
        self.assertEqual(row['action_outcome'],'format_error')

    def test_generation_audit_cannot_be_reused_for_wrong_response(self):
        _,wrapper,_=self.generate([self.boundaries['end']],[self.eos])
        with self.assertRaises(ValueError):wrapper.enrich_log('step',{'response_token_ids':[123]})
        episode=followup.new_episode(self.game,self.args)
        with self.assertRaises(ValueError):episode.react_to_output(episode.game,'</think>Action: click(1)')

    def test_trainable_model_and_incomplete_phase_are_rejected(self):
        with self.assertRaises(ValueError):budget.BudgetGenerator(nn.Linear(2,2),self.tokenizer)
        with self.assertRaises(ValueError):self.generate(self.encode('x'),[self.eos])

    def test_actual_transformers_generate_on_tiny_cpu_model(self):
        class Tokenizer:
            values={'<think>':28,'</think>':29,'\n\n':27}
            def encode(self,text,**kw):return [self.values[text]]
            def decode(self,ids,**kw):
                inverse={v:k for k,v in self.values.items()}
                return ''.join(inverse.get(x,'x') for x in ids)
        torch.set_num_threads(2)
        model=Qwen2ForCausalLM(Qwen2Config(vocab_size=32,hidden_size=8,intermediate_size=16,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=2,max_position_embeddings=1024))
        with torch.no_grad():
            for parameter in model.parameters():parameter.zero_()
        model.requires_grad_(False)
        wrapper=budget.BudgetGenerator(model,Tokenizer())
        config=GenerationConfig(max_new_tokens=322,eos_token_id=[0],pad_token_id=0,do_sample=False,use_cache=True)
        with contextlib.redirect_stdout(io.StringIO()):
            wrapper.generate(input_ids=torch.tensor([[2,28]]),generation_config=config)
        self.assertTrue(wrapper.last_generation['forced_thinking_end'])
        self.assertEqual(wrapper.last_generation['reasoning_generated_tokens'],256)
        self.assertEqual(wrapper.last_generation['final_generated_token_ids'],[0])
        # 모든 다른 토큰을 억제하면 추론 종료가 첫 토큰으로 선택된다.
        config.suppress_tokens=[i for i in range(32) if i not in (0,29)]
        wrapper.generate(input_ids=torch.tensor([[2,28]]),generation_config=config)
        self.assertTrue(wrapper.last_generation['natural_thinking_end'])
        self.assertEqual(wrapper.last_generation['reasoning_generated_tokens'],1)

    def test_cli_and_parent_guards(self):
        self.assertEqual(self.args.context_limit-self.args.max_new_tokens,3840)
        with contextlib.redirect_stderr(io.StringIO()):
            for flags in [['--check','--thinking_budget','256'],
                          self.flags+['--action_budget','128'],
                          [x for x in self.flags if x!='--thinking']]:
                with self.assertRaises(SystemExit):followup.parse_args(flags)
        previous,current=thinking_tests.ThinkingTests().metadata()
        current['settings'].update(thinking_budget=256,action_budget=64,max_new_tokens=322,context_limit=4162)
        current.update(generation_protocol=budget.MODE)
        current['source_sha256']['src/escape_budget_eval.py']='new'
        validate_parent(previous,current,'evaluate')
        for mode in ['resume','policy']:
            with self.assertRaises(ValueError):validate_parent(previous,current,mode)
        for key,value in [('thinking_budget',512),('action_budget',128),('context_limit',8192),('temperature',1.)]:
            other=copy.deepcopy(current);other['settings'][key]=value
            with self.assertRaises(ValueError):validate_parent(previous,other,'evaluate')

    def test_main_budget_dispatch_stays_frozen(self):
        original=followup.parse_args
        def revised(argv):
            return original([x for x in argv if x!='--smoke']+['--input_protocol','quoted_input_v1',
                '--thinking','--thinking_budget','256','--action_budget','64'])
        with patch.object(followup,'parse_args',side_effect=revised), \
             patch.object(budget,'read_comparison',return_value={'cpu_stub':True}), \
             patch.object(budget,'evaluate',side_effect=lambda *a,**kw:followup.trainer.evaluate(*a,**kw)) as evaluate:
            followup_tests.FollowupTests().run_stub('evaluate')
        evaluate.assert_called_once()
        self.assertEqual(evaluate.call_args.args[4].thinking_budget,256)


if __name__=='__main__':unittest.main()
