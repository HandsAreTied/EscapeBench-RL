"""실제 4B 가중치·GPU 없이 Qwen3.5 LoRA 경사와 보상 기록 연결을 검증한다."""

import contextlib
import io
import os
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from torch import nn
from peft import PeftModel
from transformers import Qwen3_5TextConfig, Qwen3_5ForCausalLM

import train_escape_ppo_qwen35 as trainer
from ppo_core import ppo_losses
# 공통 보상 중복 방지와 PPO 수학 검증도 같은 환경에서 다시 수행한다.
from test_escape_ppo import MathTests, RewardTests


class Qwen35TrainingTests(unittest.TestCase):
    def test_hybrid_lora_gradient_reference_checkpoint_and_log_prob_alignment(self):
        torch.set_num_threads(2)
        torch.manual_seed(7)
        config = Qwen3_5TextConfig(
            vocab_size=64, hidden_size=32, intermediate_size=64, num_hidden_layers=4,
            num_attention_heads=4, num_key_value_heads=2, head_dim=8,
            linear_num_key_heads=2, linear_num_value_heads=4,
            linear_key_head_dim=8, linear_value_head_dim=8,
            layer_types=['linear_attention'] * 3 + ['full_attention'],
            max_position_embeddings=128, attention_dropout=0.,
            rope_parameters=dict(rope_type='default', rope_theta=10000.,
                                 partial_rotary_factor=1., mrope_section=[2, 1, 1]))
        model, targets = trainer.attach_lora(Qwen3_5ForCausalLM(config), rank=2)
        self.assertEqual(len(targets), 19)
        head = nn.Linear(32, 1)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        model.eval()
        with torch.no_grad():
            old, old_value = trainer.policy_stats(model, head, ids, 3, .7)
            with model.disable_adapter():
                reference, _ = trainer.policy_stats(model, head, ids, 3, .7)
            logits = model(ids, use_cache=False).logits[0, 2:5]
            expected = torch.log_softmax(logits / .7, -1).gather(-1, ids[0, 3:, None]).squeeze(-1)
            torch.testing.assert_close(old, expected)
            torch.testing.assert_close(old, reference)
        optimizer = torch.optim.AdamW(
            [p for p in model.parameters() if p.requires_grad] + list(head.parameters()), lr=.01)
        model.train()
        logp, values = trainer.policy_stats(model, head, ids, 3, .7)
        torch.testing.assert_close(logp, old)
        policy, value, _, _ = ppo_losses(logp, old, values, old_value,
                                        torch.ones(3), old_value + 1)
        (policy + .5 * value).backward()
        for family in ('linear_attn', 'self_attn'):
            grads = [p.grad for n, p in model.named_parameters()
                     if family in n and p.requires_grad and p.grad is not None]
            self.assertTrue(grads)
            self.assertTrue(all(torch.isfinite(g).all() for g in grads))
            self.assertGreater(sum(float(g.abs().sum()) for g in grads), 0.)
        optimizer.step()
        model.eval()
        with torch.no_grad():
            new, _ = trainer.policy_stats(model, head, ids, 3, .7)
            self.assertFalse(torch.allclose(new, old))
            with model.disable_adapter():
                ref_after, _ = trainer.policy_stats(model, head, ids, 3, .7)
            torch.testing.assert_close(ref_after, reference)
        for name, parameter in model.named_parameters():
            if name in frozen:
                torch.testing.assert_close(parameter, frozen[name])
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            original = {k.replace('.base_layer.', '.'): v for k, v in
                        model.get_base_model().state_dict().items() if 'lora_' not in k}
            base = Qwen3_5ForCausalLM(config)
            base.load_state_dict(original, strict=True)
            restored = PeftModel.from_pretrained(base, directory).eval()
            with torch.no_grad():
                restored_logp, _ = trainer.policy_stats(restored, head, ids, 3, .7)
            torch.testing.assert_close(restored_logp, new)

    def test_collector_merges_escape_fields_and_uses_qwen_parser(self):
        # 실제 게임 전이는 CPU에서 수행하고 생성·장치 이동만 대체한다.
        episode = trainer.Episode(trainer.runner.REPO_DIR / 'data/game1-1-easy.yaml')
        observation = episode.game.describe()
        index = next(i for i, target in episode.game.action_cache.items()
                     if target[-1] == 'telephone cabinet')

        class Inputs(dict):
            def to(self, device):
                return self

        inputs = Inputs(input_ids=torch.tensor([[3, 4]]))
        episode.inputs = Mock(return_value=(observation, [], 'prompt', inputs, 0))
        tokenizer = Mock()
        tokenizer.decode.side_effect = lambda ids, **kw: (
            f'Action: click({index})' + ('<|im_end|>' if ids[-1] == 2 else ''))
        model = Mock()
        model.generate.return_value = torch.tensor([[3, 4, 1, 2]])
        logged = []
        with contextlib.redirect_stdout(io.StringIO()):
            trainer.collect_turn(model, None, tokenizer,
                                 SimpleNamespace(eos_token_id=[2], max_new_tokens=64),
                                 episode, SimpleNamespace(),
                                 lambda event, **fields: logged.append((event, fields)),
                                 'before', 101)
        step = logged[0][1]
        self.assertEqual(step['action'], f'click({index})')
        self.assertEqual(step['reward'], .2)
        self.assertFalse(step['actual_escape'])
        self.assertEqual(step['stop_token_id'], 2)
        self.assertNotIn('reward', episode.history[0])

    def test_slurm_guard_and_smoke_settings(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                trainer.parse_args([])
        with patch.dict(os.environ, {'SLURM_JOB_ID': 'cpu_test'}):
            args = trainer.parse_args(['--smoke'])
        self.assertEqual((args.updates, args.rollout_turns, args.eval_turns), (1, 2, 2))
        self.assertEqual(args.eval_seeds, [101])


if __name__ == '__main__':
    unittest.main()
