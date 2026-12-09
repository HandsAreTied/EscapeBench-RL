"""출력만 학습되는 손실, 원본 동결, 어댑터 재개 및 데이터 경계를 검증한다."""
import copy
import json
from pathlib import Path
import tempfile
import unittest

import torch
from torch.nn import functional as F
from test_escape_ppo_qwen35_9b import tiny_model
import train_escape_expert_sft as sft


class SFTTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(2)
        torch.manual_seed(9)
        self.model, _ = sft.lora.attach_lora(tiny_model(), 2)
        self.model.eval()
        self.row = dict(id='train:0', game='game1-1-easy', thinking=False,
                        prompt_input_ids=[1,2,3], response_token_ids=[4,5,6],
                        input_ids=[1,2,3,4,5,6], labels=[-100,-100,-100,4,5,6],
                        input_messages=[dict(role='user',content='Original prompt')],
                        assistant_target='Plan: Collect the tool.\nAction: click(1)')
        self.optimizer = torch.optim.AdamW([p for p in self.model.parameters() if p.requires_grad], lr=1e-3)
        self.tmp = tempfile.TemporaryDirectory(); self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)

    def step(self, model, optimizer):
        optimizer.zero_grad(set_to_none=True)
        loss = sft.action_loss(model, self.row)
        loss.backward(); optimizer.step()
        return float(loss.detach())

    def test_masked_dense_loss_and_gradients_equal_streamed(self):
        ids = torch.tensor([self.row['input_ids']])
        logits = self.model(input_ids=ids, attention_mask=torch.ones_like(ids), use_cache=False).logits
        labels = torch.tensor(self.row['labels'][1:])
        dense = F.cross_entropy(logits[0,:-1], labels, ignore_index=-100)
        dense.backward()
        grads = {n:p.grad.clone() for n,p in self.model.named_parameters() if p.grad is not None}
        self.model.zero_grad(set_to_none=True)
        streamed = sft.action_loss(self.model, self.row)
        torch.testing.assert_close(streamed, dense)
        streamed.backward()
        for name,p in self.model.named_parameters():
            if name in grads:
                torch.testing.assert_close(p.grad, grads[name], atol=1e-6, rtol=1e-5)

    def test_base_is_frozen_and_adapter_updates(self):
        frozen = {n:p.detach().clone() for n,p in self.model.named_parameters() if not p.requires_grad}
        initial = float(sft.action_loss(self.model, self.row).detach())
        for _ in range(4):
            self.step(self.model, self.optimizer)
        self.assertLess(float(sft.action_loss(self.model, self.row).detach()), initial)
        for name,p in self.model.named_parameters():
            if name in frozen:
                self.assertTrue(torch.equal(frozen[name],p))
        self.assertGreater(sum(float(p.detach().abs().sum()) for n,p in self.model.named_parameters() if 'lora_B' in n),0)

    def test_checkpoint_reproduces_next_optimizer_step(self):
        self.step(self.model, self.optimizer)
        order = [0,1,2]
        cp = sft.save_checkpoint(self.root,self.model,self.optimizer,1,1,order,{'config':{}},{'mean_nll':1.})
        clone = copy.deepcopy(self.model)
        opt2 = torch.optim.AdamW([p for p in clone.parameters() if p.requires_grad],lr=1e-3)
        with torch.no_grad():
            for p in clone.parameters():
                if p.requires_grad: p.zero_()
        state = sft.restore_checkpoint(cp,clone,opt2,order)
        self.assertEqual((state['cursor'],state['updates']),(1,1))
        self.step(self.model,self.optimizer);self.step(clone,opt2)
        for left,right in zip(self.model.parameters(),clone.parameters()):
            torch.testing.assert_close(left,right,rtol=0,atol=0)
        with self.assertRaisesRegex(ValueError,'순서'):
            sft.restore_checkpoint(cp,clone,opt2,[2,1,0])

    def test_rejects_test_data_mask_leak_and_icl(self):
        for kind in ('test','mask','icl','thinking'):
            r=copy.deepcopy(self.row)
            if kind=='test':r['game']='game3-2-easy'
            if kind=='mask':r['labels'][0]=1
            if kind=='icl':r['input_messages'][0]['content']='## Exploration decisions'
            if kind=='thinking':r['thinking']=True
            path=self.root/(kind+'.jsonl');path.write_text(json.dumps(r)+'\n')
            with self.subTest(kind=kind),self.assertRaises(ValueError):sft.read_data(path)


if __name__=='__main__':unittest.main()
