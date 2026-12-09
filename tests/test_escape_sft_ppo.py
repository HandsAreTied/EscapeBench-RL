"""작은 실제 Qwen 모델로 SFT 초기화·고정 참조·PPO·저장/재개를 CPU 검증한다."""
from contextlib import redirect_stdout
from dataclasses import asdict
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from peft import PeftModel
from test_escape_ppo_qwen35_9b import tiny_model
import train_escape_sft_ppo as app


class SftPpoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer=app.base.AutoTokenizer.from_pretrained(app.base.goal.verified_snapshot(),local_files_only=True)

    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name)
        torch.manual_seed(41)
        self.raw=tiny_model()
        self.raw_state=copy.deepcopy(self.raw.state_dict())
        parent,_=app.original.lora.attach_lora(self.raw,2)
        with torch.no_grad():
            for name,p in parent.named_parameters():
                if 'lora_B' in name:p.normal_(0,.04)
        self.source=self.root/'sft';parent.save_pretrained(self.source)
        raw=tiny_model();raw.load_state_dict(self.raw_state)
        self.model=app.attach_policy(raw,self.source,self.source)
        self.head=nn.Linear(32,1);nn.init.zeros_(self.head.weight);nn.init.zeros_(self.head.bias)
        self.args=app.parse_args(['--check','--smoke','--train_seeds','2701'])
        self.args.lora_rank=2;self.args.updates=2;self.args.rounds=1  # 저장/복원 단위 fixture만 축소
        self.cfg=app.base.settings(self.args.episode_turns,0)
        self.optimizer=self.new_optimizer(self.model,self.head)
        with app.protocol_context(),app.potential.isolated_protocol(self.args),redirect_stdout(io.StringIO()):
            self.branches=app.entry.make_branches(app.ppo.TRAIN_GAMES,[2701],self.cfg)
        self.samples=[]
        for i,b in enumerate(self.branches):
            b.generator=torch.Generator().manual_seed(b.generator_seed)
            p=b.prepare(self.tokenizer,self.cfg)
            text='Plan: Review observed clues.\nAction: memo()'
            decoded=dict(raw_output=text,output_without_eos=text,stopped_on_eos=True,stop_token_id=0,generation_truncated=False)
            event=b.commit(p,decoded,[1],0.,lambda *a,**kw:None)
            ids=torch.tensor([[1,2,3,4+i,5,6]])
            with app.protocol_context(),app.potential.isolated_protocol(self.args),torch.no_grad():
                old,value=app.ppo.policy_stats(self.model,self.head,ids,3)
                with app.reference_policy(self.model):ref,_=app.ppo.policy_stats(self.model,self.head,ids,3,with_value=False)
            self.samples.append(dict(game=b.game_name,branch_id=b.id,episode_id=0,turn=0,input_ids=ids,
                old_log_probs=old,ref_log_probs=ref,old_value=float(value),reward=1.+i,
                reward_components=event['reward_components'],terminal=False,truncated=False,
                policy_version=0,thinking=False))
        baseline=json.loads((app.original.BASELINE/'manifest.json').read_text())
        self.manifest=dict(method='SFT+PPO',training_protocol=app.PROTOCOL,train_games=list(app.ppo.TRAIN_GAMES),
            model=app.base.goal.MODEL_ID,revision=app.base.goal.REVISION,training_updates=0,adapter_loaded=True,
            source_sha256={},settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(self.args).items()},
            agent_settings=vars(self.cfg),reward_config=asdict(app.potential.reward_config(self.args)),
            instruction_by_mode=baseline['instruction_by_mode'],baseline_run=str(app.original.BASELINE),
            reference_policy='frozen_initial_sft',planned_total_updates=2,
            sft_origin=dict(reference_tensor_sha256=app.tensor_digest(app.adapter_state(self.model,app.REFERENCE))))

    def new_optimizer(self,model,head):
        return torch.optim.AdamW([dict(params=[p for p in model.parameters() if p.requires_grad],lr=1e-3),
                                 dict(params=head.parameters(),lr=1e-3)],eps=1e-5,weight_decay=0.)

    def update(self,samples=None):
        samples=copy.deepcopy(self.samples if samples is None else samples)
        with app.protocol_context(),app.potential.isolated_protocol(self.args):
            app.ppo.advantages(samples,{b.id:0. for b in self.branches},self.args)
            return app.ppo.update_policy(self.model,self.head,self.optimizer,samples,self.args,lambda *a,**kw:None,0)

    def save(self,phase='collect',samples=None):
        with redirect_stdout(io.StringIO()):fps=app.original.fingerprints(self.branches,self.tokenizer,self.cfg)
        if samples is None:samples=copy.deepcopy(self.samples[:1] if phase=='collect' else self.samples)
        runtime=dict(update=0,total_turns=len(samples),samples=samples,phase=phase,fingerprints=fps)
        with app.protocol_context():
            return app.save_training(self.root,self.model,self.head,self.optimizer,self.branches,self.manifest,runtime)

    def restore(self,path,env,state):
        raw=tiny_model();raw.load_state_dict(self.raw_state)
        self.model=app.attach_policy(raw,path/'adapter',path/'adapter'/app.REFERENCE)
        self.head=nn.Linear(32,1)
        self.optimizer=self.new_optimizer(self.model,self.head)
        self.branches=app.ppo.restore_training(path,self.model,self.head,self.optimizer,env,state,'cpu')
        self.model.eval();self.head.eval()

    def test_sft_actor_and_reference_equal_but_differ_from_original(self):
        require=app.require
        require(app.tensor_digest(app.adapter_state(self.model))==app.tensor_digest(app.adapter_state(self.model,app.REFERENCE)), '초기 값 불일치')
        ids=self.samples[0]['input_ids']
        with app.protocol_context(),app.potential.isolated_protocol(self.args),torch.no_grad(),self.model.disable_adapter():
            original,_=app.ppo.policy_stats(self.model,self.head,ids,3,with_value=False)
        self.assertGreater(float((original-self.samples[0]['ref_log_probs']).abs().max()),1e-5)
        self.assertEqual(len(self.optimizer.state),0)
        self.assertEqual(float(self.head.weight.detach().abs().sum()),0.)
        self.assertTrue(all('lora_' in n and '.default.' in n for n,p in self.model.named_parameters() if p.requires_grad))

    def test_reference_context_restores_flags_on_exception(self):
        before={n:p.requires_grad for n,p in self.model.named_parameters()}
        with self.assertRaisesRegex(RuntimeError,'test'):
            with app.reference_policy(self.model):
                self.assertFalse(any(p.requires_grad for p in self.model.parameters()))
                raise RuntimeError('test')
        self.assertEqual(self.model.active_adapter,'default')
        self.assertEqual(before,{n:p.requires_grad for n,p in self.model.named_parameters()})

    def test_actual_update_changes_actor_and_critic_but_not_reference_or_base(self):
        frozen={n:p.detach().clone() for n,p in self.model.named_parameters() if not p.requires_grad}
        stats=self.update()
        self.assertGreater(stats['adapter_delta_l2'],0.)
        self.assertGreater(stats['optimizer_steps'],0)
        self.assertGreater(float(self.head.weight.detach().abs().sum()),0.)
        for n,p in self.model.named_parameters():
            if n in frozen:torch.testing.assert_close(p,frozen[n],atol=0,rtol=0)
        with app.protocol_context(),app.potential.isolated_protocol(self.args),app.reference_policy(self.model):
            ref,_=app.ppo.policy_stats(self.model,self.head,self.samples[0]['input_ids'],3,with_value=False)
        torch.testing.assert_close(ref,self.samples[0]['ref_log_probs'],rtol=0,atol=0)
        self.assertTrue(all(p.grad is None for n,p in self.model.named_parameters() if f'.{app.REFERENCE}.' in n))

    def test_partial_checkpoint_has_reference_and_restores_prompt_plan_rng(self):
        path=self.save()
        expected=[torch.rand(4,generator=b.generator) for b in self.branches]
        path,manifest,env,state=app.read_checkpoint(path)
        app.lifecycle.verify_fingerprints(env,self.tokenizer,self.cfg)
        self.restore(path,env,state)
        self.assertEqual(len(env['runtime']['samples']),1)
        for b,want in zip(self.branches,expected):
            torch.testing.assert_close(torch.rand(4,generator=b.generator),want,atol=0,rtol=0)
            self.assertEqual(b.saved_plan,'Review observed clues.')
        self.assertEqual(app.tensor_digest(app.adapter_state(self.model,app.REFERENCE)),manifest['sft_origin']['reference_tensor_sha256'])

    def test_ready_resume_next_update_is_identical_and_eval_actor_matches(self):
        self.update()
        # 현재 정책으로 다시 수집한 표본을 만들어 ready 경계를 저장한다.
        with app.protocol_context(),app.potential.isolated_protocol(self.args),torch.no_grad():
            for sample in self.samples:
                old,v=app.ppo.policy_stats(self.model,self.head,sample['input_ids'],3)
                sample['old_log_probs']=old;sample['old_value']=float(v)
        path=self.save('ready')
        _,_,env,state=app.read_checkpoint(path)
        self.assertTrue(state['optimizer']['state'])
        self.restore(path,env,state);self.update(env['runtime']['samples'])
        wanted=copy.deepcopy(self.model.state_dict());wanted_head=copy.deepcopy(self.head.state_dict())
        _,_,env,state=app.read_checkpoint(path)
        self.restore(path,env,state);self.update(env['runtime']['samples'])
        for k,v in self.model.state_dict().items():torch.testing.assert_close(v,wanted[k],atol=0,rtol=0)
        for k,v in self.head.state_dict().items():torch.testing.assert_close(v,wanted_head[k],atol=0,rtol=0)
        # 실제 평가 로딩과 같은 단일 actor adapter 경로를 검증한다.
        raw=tiny_model();raw.load_state_dict(self.raw_state)
        frozen=PeftModel.from_pretrained(raw,str(path/'adapter'),is_trainable=False).eval()
        raw=tiny_model();raw.load_state_dict(self.raw_state)
        restored=app.attach_policy(raw,path/'adapter',path/'adapter'/app.REFERENCE)
        with torch.no_grad():
            ids=self.samples[0]['input_ids']
            torch.testing.assert_close(frozen(ids).logits,restored(ids).logits,rtol=0,atol=0)
        self.assertFalse(any(p.requires_grad for p in frozen.parameters()))

    def test_collection_uses_frozen_sft_reference_after_update(self):
        self.update()
        b=self.branches[0]
        prepared=b.prepare(self.tokenizer,self.cfg)
        prepared['ids']=[1,2,3]
        text='Plan: Review observed clues.\nAction: memo()'
        decoded=dict(raw_output=text,output_without_eos=text,stopped_on_eos=True,stop_token_id=0,generation_truncated=False)
        with app.protocol_context(),app.potential.isolated_protocol(self.args):
            with patch.object(app.entry,'try_generate',return_value=[(decoded,[4,5,6])]):
                samples=app.original.consume_batch(self.model,self.head,self.tokenizer,None,[prepared],self.cfg,1,float('inf'),lambda *a,**kw:None)
            with app.reference_policy(self.model):
                expected,_=app.ppo.policy_stats(self.model,self.head,torch.tensor([[1,2,3,4,5,6]]),3,with_value=False)
        self.assertEqual(len(samples),1)
        self.assertEqual(samples[0]['policy_version'],1)
        torch.testing.assert_close(samples[0]['ref_log_probs'],expected,rtol=0,atol=0)
        self.assertGreater(float((samples[0]['old_log_probs']-expected).abs().max()),0.)
        self.assertEqual(self.model.active_adapter,'default')

    def test_missing_reference_and_changed_reference_rejected(self):
        path=self.save()
        hashes=json.loads((path/'integrity.json').read_text());del hashes[f'adapter/{app.REFERENCE}/adapter_config.json']
        (path/'integrity.json').write_text(json.dumps(hashes))
        with self.assertRaisesRegex(ValueError,'필수 파일'):app.read_checkpoint(path)
        with torch.no_grad():
            next(p for n,p in self.model.named_parameters() if f'.{app.REFERENCE}.' in n).add_(.1)
        with self.assertRaisesRegex(ValueError,'reference가 변경'):self.save()

    def test_cpu_resume_and_eval_preflight_preserve_baseline_settings(self):
        path=self.save()
        with patch.object(app.potential,'load_model',side_effect=AssertionError('GPU forbidden')),redirect_stdout(io.StringIO()):
            app.resume_main(['--checkpoint',str(path),'--check','--log_dir',str(self.root/'resume')])
            app.eval_main(['--checkpoint',str(path),'--check','--log_dir',str(self.root/'eval')])
        resume=json.loads(next((self.root/'resume').glob('*/preflight.json')).read_text())
        self.assertTrue(resume['fingerprints_match'])
        self.assertEqual(resume['remaining_updates'],2)
        manifest=json.loads(next((self.root/'eval').glob('*/manifest.json')).read_text())
        baseline=json.loads((app.original.BASELINE/'manifest.json').read_text())
        for k in ['games','seeds','turns','settings','instruction_by_mode']:self.assertEqual(manifest[k],baseline[k])
        self.assertEqual(manifest['training_updates'],0)

    def test_smoke_collects_multiple_turns_to_avoid_zero_initial_advantage(self):
        args=app.parse_args(['--check','--smoke','--train_seeds','2701'])
        self.assertEqual((args.updates,args.rounds,args.minibatch_turns),(1,8,2))
        self.assertEqual(args.updates*args.rounds*len(args.train_seeds)*2,16)
        def build(rounds):
            return [dict(game=g,branch_id=g,episode_id=0,turn=t,reward=-.001,
                         old_value=0.,old_log_probs=torch.zeros(2),ref_log_probs=torch.zeros(2),
                         terminal=False,truncated=False)
                    for g in app.ppo.TRAIN_GAMES for t in range(rounds)]
        boots={g:0. for g in app.ppo.TRAIN_GAMES}
        short=build(1)
        stats=app.ppo.advantages(short,boots,args)
        self.assertEqual(stats['advantage_std'],0.)
        self.assertTrue(all(s['advantage']==0 for s in short))
        longer=build(args.rounds)
        stats=app.ppo.advantages(longer,boots,args)
        self.assertGreater(stats['advantage_std'],0.)
        self.assertTrue(any(s['advantage']>0 for s in longer))
        self.assertTrue(any(s['advantage']<0 for s in longer))
        self.assertTrue(all(s['reward']==-.001 for s in longer))

    def test_default_training_budget_and_actual_sft_integrity(self):
        args=app.parse_args(['--check'])
        old=json.loads((app.PPO_RUN/'manifest.json').read_text())
        for k in app.SHARED_SETTINGS:self.assertEqual(getattr(args,k),old['settings'][k])
        self.assertEqual(args.updates*args.rounds*len(args.train_seeds)*2,16384)
        origin=app.validate_sft(app.SFT_CHECKPOINT,8)
        self.assertEqual((origin['sft_updates'],origin['sft_samples']),(66,523))
        with self.assertRaises(ValueError):app.validate_sft(app.SFT_CHECKPOINT,4)
        before=app.ppo.PROTOCOL
        with self.assertRaises(ValueError):app.read_checkpoint(app.SFT_CHECKPOINT)
        self.assertEqual(app.ppo.PROTOCOL,before)


if __name__=='__main__':unittest.main()
