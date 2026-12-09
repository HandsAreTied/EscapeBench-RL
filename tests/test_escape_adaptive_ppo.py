"""실제 CPU 토큰 확률·LoRA 갱신·전환 경계·체크포인트·진입점을 검증한다."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from peft import LoraConfig, get_peft_model
from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM

import escape_adaptive_thinking as adaptive
import escape_adaptive_ppo as mixed
import train_escape_ppo_qwen35_9b_adaptive as entry
import escape_ppo_resume as storage


def metadata():
    result = json.loads((mixed.REFERENCE_RUN/'manifest.json').read_text())
    args = entry.parse_args(['--check'])
    result['settings'] = {k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    result['training_protocol'] = mixed.TRAINING_PROTOCOL
    result['adaptive_reasoning']['training_allowed'] = True
    result['initial_updates'] = 0
    for name in ('src/escape_adaptive_ppo.py','src/train_escape_ppo_qwen35_9b_adaptive.py'):
        result['source_sha256'][name] = entry.goal.sha256(entry.goal.WORKSPACE/name)
    return result


@contextlib.contextmanager
def cpu_device():
    # 공통 GPU 코드의 장치 이동만 CPU로 바꾼다. 수집/확률/GAE/PPO는 실제 구현이다.
    original = torch.Tensor.to
    def to(tensor, *args, **kwargs):
        if args and str(args[0]) == 'cuda':args = ('cpu', *args[1:])
        if str(kwargs.get('device')) == 'cuda':kwargs['device'] = 'cpu'
        return original(tensor, *args, **kwargs)
    with patch.object(torch.Tensor, 'to', to), contextlib.redirect_stdout(io.StringIO()):
        yield


class MixedPPOTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer = entry.AutoTokenizer.from_pretrained(entry.goal.verified_snapshot(),local_files_only=True)
        cls.game = entry.runner.REPO_DIR/'data/game1-1-easy.yaml'

    def setUp(self):
        torch.manual_seed(21);random.seed(21)
        self.args = entry.parse_args(['--check','--rollout_turns','4','--updates','1'])
        self.args.ppo_epochs = 1
        self.args.minibatch_turns = 4
        config = Qwen2Config(vocab_size=len(self.tokenizer), hidden_size=8, intermediate_size=16,
            num_hidden_layers=1,num_attention_heads=2,num_key_value_heads=1,
            max_position_embeddings=8192,attention_dropout=0.,tie_word_embeddings=True)
        self.base = Qwen2ForCausalLM(config)
        self.model = get_peft_model(self.base,LoraConfig(task_type='CAUSAL_LM',r=2,lora_alpha=4,
            lora_dropout=0.,bias='none',target_modules=['q_proj','v_proj']))
        self.head = nn.Linear(8,1)
        self.optimizer = torch.optim.AdamW([
            dict(params=[p for p in self.model.parameters() if p.requires_grad],lr=1e-3),
            dict(params=self.head.parameters(),lr=1e-3)],eps=1e-5,weight_decay=0.)
        self.generation = GenerationConfig(max_new_tokens=2048,eos_token_id=[self.tokenizer.eos_token_id])
        self.events = []
        self.log = lambda event,**fields:self.events.append(dict(event=event,**fields))
        self.calls = []

    def scripted(self, texts):
        def generate(**kw):
            text = texts[len(self.calls)%len(texts)]
            config = kw['generation_config']
            self.calls.append(config.max_new_tokens)
            response = text if isinstance(text,list) else self.tokenizer.encode(text,add_special_tokens=False)+[self.tokenizer.eos_token_id]
            return torch.cat([kw['input_ids'],torch.tensor([response])],dim=1)
        self.model.generate = Mock(side_effect=generate)

    def collect(self, texts, *, args=None, episode=None, final=False):
        self.scripted(texts)
        args = args or self.args
        ep = episode or entry.new_episode(self.game,args)
        with cpu_device():
            return mixed.collect_rollout(self.model,self.head,self.tokenizer,self.generation,ep,args,
                self.log,self.game,0,[],final_update=final)

    def test_mixed_collection_likelihood_and_real_lora_update(self):
        samples,ep = self.collect(['bad']*3+['Inspect the visible item.</think>Action: click(1)'])
        self.assertEqual(self.calls,[256,256,256,2048])
        self.assertEqual([s['thinking'] for s in samples],[False]*3+[True])
        self.assertEqual(ep.turn,4)
        self.assertEqual(self.generation.max_new_tokens,2048)
        for sample in samples:
            size = len(sample['old_values'])
            self.assertEqual(len(sample['old_log_probs']),size)
            self.assertGreater(sample['input_ids'].shape[1],size)
            with torch.no_grad():
                prob,value = entry.trainer.policy_stats(self.model,self.head,sample['input_ids'],size,self.args.temperature)
            torch.testing.assert_close(prob,sample['old_log_probs'],rtol=0,atol=0)
            torch.testing.assert_close(value,sample['old_values'],rtol=0,atol=0)
        self.assertGreater(len(samples[-1]['old_values']),len(samples[0]['old_values']))
        frozen = {k:v.detach().clone() for k,v in self.model.named_parameters() if not v.requires_grad}
        head_before = self.head.weight.detach().clone()
        with cpu_device():
            boot = mixed.bootstrap_value(self.model,self.head,self.tokenizer,ep,self.args)
            std = entry.trainer.prepare_advantages(samples,boot,self.args)
            stats = entry.trainer.update_policy(self.model,self.head,self.optimizer,samples,self.args,self.log,0)
        self.assertGreater(std,0)
        self.assertGreater(stats['adapter_delta_l2'],0)
        self.assertGreater(stats['optimizer_steps'],0)
        self.assertFalse(torch.equal(head_before,self.head.weight))
        for k,v in self.model.named_parameters():
            if k in frozen:torch.testing.assert_close(v,frozen[k],rtol=0,atol=0)
        self.assertTrue(all(torch.isfinite(s['advantages']).all() for s in samples))
        self.assertTrue(any(r['event']=='optimizer_step' for r in self.events))

    def test_actual_sampling_scores_match_response_log_probs_in_both_modes(self):
        self.model.eval()
        for active in (False,True):
            ep = entry.new_episode(self.game,self.args)
            if active:ep.reasoning_controller.streak = 3
            selected = adaptive.turn_args(self.args,active)
            _,_,_,inputs,_ = ep.inputs(self.tokenizer,selected)
            config = GenerationConfig(max_new_tokens=3,do_sample=True,temperature=.7,
                top_p=1.,top_k=0,repetition_penalty=1.,eos_token_id=[self.tokenizer.eos_token_id],
                pad_token_id=self.tokenizer.eos_token_id,return_dict_in_generate=True,output_scores=True)
            with torch.no_grad():
                result = self.model.generate(**inputs,generation_config=config)
                size = len(result.scores)
                computed,_ = entry.trainer.policy_stats(self.model,self.head,result.sequences,size,.7)
                targets = result.sequences[0,-size:]
                expected = torch.stack([torch.log_softmax(scores[0].float(),dim=-1)[token]
                    for scores,token in zip(result.scores,targets)])
            torch.testing.assert_close(computed,expected,rtol=1e-5,atol=1e-5)

    def test_mixed_gae_timeout_does_not_leak_next_episode_reward(self):
        samples = []
        for size,reward,terminal in [(3,.2,False),(1,5.,True)]:
            samples.append(dict(old_log_probs=torch.zeros(size),ref_log_probs=torch.zeros(size),
                old_values=torch.zeros(size),reward=reward,terminal=terminal,truncated=not terminal,
                timeout_value=1.))
        entry.trainer.prepare_advantages(samples,999.,self.args)
        torch.testing.assert_close(samples[0]['returns'],torch.full((3,),1.19))
        torch.testing.assert_close(samples[1]['returns'],torch.tensor([5.]))

    def test_rollout_continuity_and_bootstrap_use_next_on_prompt(self):
        self.args.rollout_turns = 3
        samples,ep = self.collect(['bad']*3)
        self.assertTrue(ep.reasoning_controller.thinking)
        with cpu_device(),patch.object(entry.trainer,'bootstrap_value',wraps=entry.trainer.bootstrap_value) as value:
            mixed.bootstrap_value(self.model,self.head,self.tokenizer,ep,self.args)
        self.assertTrue(value.call_args.args[-1].thinking)
        self.assertEqual(ep.turn,3)
        self.assertEqual(ep.reasoning_controller.streak,3)
        self.args.rollout_turns = 1
        self.calls.clear()
        more,same = self.collect(['Think.</think>Action: memo()'],episode=ep)
        self.assertIs(same,ep)
        self.assertEqual(ep.turn,4)
        self.assertTrue(more[0]['thinking'])
        self.assertFalse(ep.reasoning_controller.thinking)
        self.assertEqual(more[0]['reward'],0.)

    def test_episode_limit_bootstrap_then_reset_controller(self):
        self.args.episode_turns = 3
        samples,ep = self.collect(['bad']*4)
        self.assertTrue(samples[2]['truncated'])
        self.assertFalse(samples[2]['terminal'])
        self.assertTrue(next(r for r in self.events if r['event']=='time_limit')['bootstrap_thinking'])
        self.assertEqual([s['episode_id'] for s in samples],[0,0,0,1])
        self.assertFalse(samples[3]['thinking'])
        self.assertEqual(ep.reasoning_controller.streak,1)

    def test_final_segment_and_truncated_on_output(self):
        token = self.tokenizer.encode(' word',add_special_tokens=False)[0]
        samples,ep = self.collect(['bad']*3+[[token]*2048],final=True)
        self.assertTrue(samples[-1]['segment_truncated'])
        self.assertIn('timeout_value',samples[-1])
        steps = [r for r in self.events if r['event']=='step']
        self.assertEqual(steps[-1]['parse_error'],'generation_truncated')
        self.assertEqual(len(samples[-1]['old_log_probs']),2048)
        self.assertFalse(ep.reasoning_controller.thinking)

    def test_evaluation_keeps_weights_and_optimizer_and_resets_seeds(self):
        self.scripted(['bad']*3+['Think.</think>Action: memo()'])
        self.args.eval_turns = 4
        weights = {k:v.clone() for k,v in self.model.state_dict().items()}
        with cpu_device(),patch.object(entry.trainer,'policy_stats',side_effect=AssertionError('평가에서 PPO 확률 계산')):
            results = mixed.evaluate(self.model,self.head,self.tokenizer,self.generation,self.args,self.log,self.game,'before')
        self.assertEqual([r['reasoning_on_turns'] for r in results],[1,1])
        self.assertEqual(self.calls,[256,256,256,2048]*2)
        self.assertFalse(self.optimizer.state)
        for k,v in weights.items():torch.testing.assert_close(v,self.model.state_dict()[k],rtol=0,atol=0)
        self.assertTrue(any(p.requires_grad for p in self.model.parameters()))

    def test_checkpoint_restore_then_next_ppo_update_matches(self):
        samples,ep = self.collect(['bad']*3+['Think.</think>Action: memo()'],final=True)
        with cpu_device():
            entry.trainer.prepare_advantages(samples,0.,self.args)
            entry.trainer.update_policy(self.model,self.head,self.optimizer,samples,self.args,self.log,0)
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            with patch.object(torch.cuda,'get_rng_state_all',return_value=[]):
                cp = storage.save_checkpoint(root,self.model,self.head,self.optimizer,samples,0,4)
            state = torch.load(cp/'training_state.pt',weights_only=True)
            saved = torch.load(root/'rollout_001.pt',weights_only=True)
            self.assertEqual([s['thinking'] for s in saved],[False,False,False,True])
            with cpu_device():
                entry.trainer.update_policy(self.model,self.head,self.optimizer,samples,self.args,self.log,1)
            expected = {k:v.clone() for k,v in self.model.state_dict().items()}
            head_expected = copy.deepcopy(self.head.state_dict())
            storage.restore_training(self.model,self.head,self.optimizer,cp,state)
            with patch.object(torch.cuda,'device_count',return_value=0),patch.object(torch.cuda,'set_rng_state_all'):
                storage.restore_rng(state)
            with cpu_device():
                entry.trainer.update_policy(self.model,self.head,self.optimizer,saved,self.args,self.log,1)
            for k,v in expected.items():torch.testing.assert_close(v,self.model.state_dict()[k],rtol=0,atol=0)
            for k,v in head_expected.items():torch.testing.assert_close(v,self.head.state_dict()[k],rtol=0,atol=0)


class GuardTests(unittest.TestCase):
    def test_defaults_and_smoke_preserve_hints_and_rule(self):
        args = entry.parse_args(['--check'])
        self.assertEqual((args.updates,args.rollout_turns,args.episode_turns),(64,32,2048))
        self.assertEqual(args.eval_seeds,[202,303])
        self.assertEqual(args.init_policy,mixed.DEFAULT_POLICY)
        smoke = entry.parse_args(['--check','--smoke'])
        self.assertEqual((smoke.hint_stuck_turns,smoke.hint_window_turns,smoke.reasoning_trigger),(50,10,3))
        with patch.dict(os.environ,{},clear=True),contextlib.redirect_stderr(io.StringIO()):
            for flags in [[],['--check','--resume','x','--init_policy','y'],['--check','--reset_episode_on_resume']]:
                with self.assertRaises(SystemExit):entry.parse_args(flags)

    def test_real_checkpoint_initialization_and_baseline_guards(self):
        current = metadata()
        state,origin = mixed.read_checkpoint(mixed.DEFAULT_POLICY,current,'policy')
        self.assertIsNone(state)
        self.assertEqual(origin['parent_train_turns'],1024)
        self.assertEqual(origin['mode'],'policy_only')
        self.assertIn('optimizer',origin['reset'])
        for section,key,value in [('settings','reasoning_trigger',1),('settings','hint_stuck_turns',0),
                ('reward','repeat_penalty',0),('source_sha256','src/escape_adaptive_thinking.py','changed')]:
            other = copy.deepcopy(current);other[section][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):mixed.validate_reference(other)
        for mode in ['resume','evaluate']:
            with self.assertRaises(ValueError):mixed.read_checkpoint(mixed.DEFAULT_POLICY,current,mode)

    def test_resume_rejects_source_or_learning_change_and_smoke_promotion(self):
        previous = metadata()
        mixed.validate_resume(previous,copy.deepcopy(previous))
        for section,key,value in [('settings','learning_rate',.001),('settings','smoke',True),
                ('source_sha256','src/escape_adaptive_ppo.py','changed')]:
            current = copy.deepcopy(previous);current[section][key] = value
            with self.subTest(key=key),self.assertRaises(ValueError):mixed.validate_resume(previous,current)
        current = copy.deepcopy(previous)
        current['settings'].update(updates=2,eval_seeds=[404],eval_turns=64)
        mixed.validate_resume(previous,current)

    def test_resume_boundary_and_explicit_midgame_reset(self):
        current = metadata();current['settings']['rollout_turns'] = 2
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory);cp = root/'checkpoint_001';cp.mkdir()
            (root/'manifest.json').write_text(json.dumps(current))
            config = json.loads((mixed.DEFAULT_POLICY/'adapter_config.json').read_text())
            (cp/'adapter_config.json').write_text(json.dumps(config))
            (cp/'adapter_model.safetensors').write_bytes(b'fixture; restore tested with real LoRA separately')
            state = dict(value_head={},optimizer={},update=0,completed_train_turns=2,next_episode_id=1,
                torch_rng=torch.get_rng_state(),cuda_rng=[],random_rng=random.getstate())
            torch.save(state,cp/'training_state.pt')
            samples = [dict(terminal=False,truncated=False,episode_id=0,episode_turn=i) for i in range(2)]
            torch.save(samples,root/'rollout_001.pt')
            with self.assertRaisesRegex(ValueError,'reset_episode'):
                mixed.read_checkpoint(cp,current,'resume')
            _,info = mixed.read_checkpoint(cp,current,'resume',True)
            self.assertEqual((info['completed_train_turns'],info['discarded_game_turns']),(2,2))
            samples[-1]['terminal'] = True
            torch.save(samples,root/'rollout_001.pt')
            _,info = mixed.read_checkpoint(cp,current,'resume')
            self.assertEqual(info['recovery'],'episode_boundary')
            state['completed_train_turns'] = 3
            torch.save(state,cp/'training_state.pt')
            with self.assertRaises(ValueError):mixed.read_checkpoint(cp,current,'resume')


class EntryTests(unittest.TestCase):
    def run_entry(self,mode):
        base = nn.Linear(3,2);base.config = SimpleNamespace(hidden_size=2)
        model = nn.Linear(3,2)
        sample = dict(reward=.2,terminal=True,truncated=False,thinking=True,
            old_values=torch.zeros(1),old_log_probs=torch.zeros(1),ref_log_probs=torch.zeros(1))
        with tempfile.TemporaryDirectory() as directory,contextlib.ExitStack() as stack:
            stack.enter_context(patch.dict(os.environ,{'SLURM_JOB_ID':'CPU_STUB'}))
            for name,value in [('is_available',True),('get_device_name','CPU'),('max_memory_allocated',0),('max_memory_reserved',0)]:
                stack.enter_context(patch.object(torch.cuda,name,return_value=value))
            stack.enter_context(patch.object(entry.AutoTokenizer,'from_pretrained',return_value=Mock()))
            stack.enter_context(patch.object(entry.runner,'load_text_model',return_value=(base,{})))
            stack.enter_context(patch.object(entry.trainer,'attach_lora',return_value=(model,['target'])))
            stack.enter_context(patch.object(nn.Linear,'to',lambda self,*a,**kw:self))
            stack.enter_context(patch.object(entry.runner,'make_generation_config',return_value=SimpleNamespace(to_dict=lambda:{})))
            evaluate = stack.enter_context(patch.object(mixed,'evaluate',return_value=[dict(actual_escape=False)]))
            collect = stack.enter_context(patch.object(entry,'collect_rollout',side_effect=lambda *a,**kw:([sample],a[4])))
            stack.enter_context(patch.object(entry.trainer,'prepare_advantages',return_value=1.))
            update = stack.enter_context(patch.object(entry.trainer,'update_policy',return_value=dict(optimizer_steps=1,adapter_delta_l2=.1)))
            save = stack.enter_context(patch.object(entry,'save_checkpoint',return_value=Path(directory)/'checkpoint'))
            restore = stack.enter_context(patch.object(entry,'restore_training'))
            adapter = stack.enter_context(patch.object(entry,'restore_adapter'))
            rng = stack.enter_context(patch.object(entry,'restore_rng'))
            stack.enter_context(patch.object(entry,'read_checkpoint',return_value=({},dict(completed_updates=2,completed_train_turns=16,next_episode_id=1,mode=mode))))
            stack.enter_context(contextlib.redirect_stdout(io.StringIO()))
            flags = ['--smoke','--log_dir',directory]
            flags += [{'resume':'--resume','policy':'--init_policy','evaluate':'--eval_checkpoint'}[mode],'fixture']
            entry.main(flags)
            root = next(Path(directory).iterdir())
            summary = json.loads((root/'summary.json').read_text())
            self.assertEqual(summary['reason'],'completed')
            self.assertEqual(summary['training_protocol'],mixed.TRAINING_PROTOCOL)
            phases = [call.args[7] for call in evaluate.call_args_list]
            if mode == 'evaluate':
                self.assertEqual(phases,['checkpoint_eval'])
                update.assert_not_called();collect.assert_not_called();save.assert_not_called()
                adapter.assert_called_once()
            else:
                collect.assert_called_once();update.assert_called_once();save.assert_called_once()
                self.assertEqual(summary['updates'][0]['reasoning_on_turns'],1)
                if mode == 'resume':
                    self.assertEqual(phases,['after']);restore.assert_called_once();rng.assert_called_once()
                    self.assertEqual(save.call_args.args[-2:],(2,24))
                else:
                    self.assertEqual(phases,['before','after']);adapter.assert_called_once()
                    self.assertEqual(save.call_args.args[-2:],(0,8))

    def test_entry_policy_pre_train_save_post(self):self.run_entry('policy')
    def test_entry_resume_only_post_eval(self):self.run_entry('resume')
    def test_entry_evaluate_no_training(self):self.run_entry('evaluate')


if __name__ == '__main__':unittest.main()
