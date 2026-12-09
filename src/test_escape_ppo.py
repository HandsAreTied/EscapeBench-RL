"""보상 중복, 실제 종료 판정, PPO 수학과 작은 모델의 경사를 CPU에서 검증한다."""

import contextlib
import io
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from peft import LoraConfig, PeftModel, get_peft_model
from transformers import Qwen2Config, Qwen2ForCausalLM

import play_escape_deepseek as runner
from escape_rewards import RewardTracker, actual_escape
from ppo_core import ppo_losses, sampled_log_probs, token_gae
from train_escape_ppo import parse_args, policy_stats


class RewardTests(unittest.TestCase):
    def setUp(self):
        runner.global_vars.reset_global_vars()
        self.game = runner.Graph(str(runner.REPO_DIR / 'data/game1-1-easy.yaml'), use_index=True)
        self.tracker = RewardTracker(self.game)

    def act(self, command):
        self.game.describe()
        with contextlib.redirect_stdout(io.StringIO()):
            result = runner.react_to_output(self.game, 'Reason.</think>Action: ' + command)
        return result, self.tracker.score(self.game, result)

    def named_action(self, command, name):
        self.game.describe()
        index = next(i for i, target in self.game.action_cache.items() if target[-1] == name)
        return self.act(f'{command}({index})')

    def test_first_progress_tool_and_repeat_rewards(self):
        result, score = self.named_action('click', 'telephone cabinet')
        self.assertAlmostEqual(score['reward'], 0.2)
        self.assertEqual(self.tracker.score(self.game, result)['reward'], 0)
        _, score = self.named_action('move', 'telephone cabinet close-up')
        self.assertEqual(score['reward'], 0)
        result, score = self.named_action('click', 'hairpin')
        self.assertAlmostEqual(score['reward'], 0.1)
        self.assertEqual(score['new_tools'], ['hairpin'])
        self.assertEqual(self.tracker.score(self.game, result)['reward'], 0)
        self.game.describe()
        drawer = next(i for i, target in self.game.action_cache.items() if target[-1] == 'drawer')
        result, score = self.act(f'apply(1, {drawer})')
        self.assertAlmostEqual(score['reward'], 0.2)
        self.assertEqual(self.tracker.score(self.game, result)['reward'], 0)

    def test_errors_and_text_do_not_forge_escape(self):
        for command in ['MOVE(SCENE_NUMBER)', 'apply(99, 1)']:
            _, score = self.act(command)
            self.assertEqual(score['reward'], -0.05)
            self.assertFalse(score['actual_escape'])
        self.assertEqual(self.tracker.score(self.game, {'error_type': None,
                         'game_end_detected': True, 'feedback': 'GAME END'})['reward'], 0)
        self.assertFalse(actual_escape(self.game))

    def test_actual_exit_and_no_repeated_success_reward(self):
        # 정답은 테스트의 환경 전이 검증에만 쓰며 정책 프롬프트에는 넣지 않는다.
        self.game.describe()
        exit_index = next(i for i, target in self.game.action_cache.items()
                          if target[-1] == 'right door to the exit')
        _, wrong = self.act(f'input(000000000, {exit_index})')
        self.assertFalse(wrong['actual_escape'])
        result, score = self.act(f'input(655324223, {exit_index})')
        self.assertTrue(score['actual_escape'])
        self.assertEqual(score['reward_components']['escape'], 10)
        self.assertEqual(self.tracker.score(self.game, result)['reward'], 0)

    def test_successful_craft_is_rewarded_once(self):
        from env.tool import Tool
        runner.global_vars.bag.add_tool(Tool({'name': 'shell', 'states': [
            {'desc': 'shell', 'wait_for': ['cell']}, {'desc': 'assembled'}]}))
        runner.global_vars.bag.add_tool(Tool({'name': 'cell', 'states': [
            {'desc': 'cell', 'apply_to': ['shell']}]}))
        self.tracker = RewardTracker(self.game)
        result, score = self.act('craft(1, 2)')
        self.assertAlmostEqual(score['reward'], 0.2)
        self.assertEqual(self.tracker.score(self.game, result)['reward'], 0)


class MathTests(unittest.TestCase):
    def test_gae_carries_between_turns_and_stops_at_terminal(self):
        rewards = torch.tensor([0., 1., 0., 2.])
        values = torch.zeros(4)
        discounts = torch.tensor([1., .9, 1., 0.])
        advantages, returns = token_gae(rewards, values, discounts, torch.ones(4), 100.)
        torch.testing.assert_close(advantages, torch.tensor([2.8, 2.8, 2., 2.]))
        discounts[1] = 0
        advantages, _ = token_gae(rewards, values, discounts, torch.ones(4), 100.)
        torch.testing.assert_close(advantages, torch.tensor([1., 1., 2., 2.]))

    def test_rollout_cut_bootstraps_instead_of_becoming_terminal(self):
        a, ret = token_gae(torch.tensor([1.]), torch.tensor([.2]),
                          torch.tensor([.9]), torch.tensor([.95]), 2.)
        torch.testing.assert_close(a, torch.tensor([2.6]))
        torch.testing.assert_close(ret, torch.tensor([2.8]))

    def test_clipping_positive_negative_advantages_and_values(self):
        log_probs = torch.tensor([2., .5]).log().requires_grad_()
        value = torch.tensor([2., 2.], requires_grad=True)
        policy, vloss, _, fraction = ppo_losses(log_probs, torch.zeros(2), value,
                 torch.zeros(2), torch.tensor([1., -1.]), torch.tensor([2., 2.]))
        self.assertAlmostEqual(float(policy), -0.2, places=6)
        self.assertAlmostEqual(float(vloss), 1.62, places=6)
        self.assertEqual(float(fraction), 1.)
        policy.backward()
        torch.testing.assert_close(log_probs.grad, torch.zeros(2))

    def test_temperature_and_target_alignment(self):
        logits = torch.randn(5, 11)
        target = torch.tensor([1, 2, 3, 4, 5])
        expected = torch.log_softmax(logits / .6, -1).gather(-1, target[:, None]).squeeze(-1)
        torch.testing.assert_close(sampled_log_probs(logits, target, .6), expected)


class TinyPolicyTests(unittest.TestCase):
    def test_adapter_update_reference_freeze_checkpoint_and_probability_alignment(self):
        torch.manual_seed(7)
        config = Qwen2Config(vocab_size=32, hidden_size=16, intermediate_size=32,
                            num_hidden_layers=1, num_attention_heads=2,
                            num_key_value_heads=1, attention_dropout=0.)
        base = Qwen2ForCausalLM(config)
        model = get_peft_model(base, LoraConfig(task_type='CAUSAL_LM', r=2, lora_alpha=4,
                              lora_dropout=0., target_modules=['q_proj', 'v_proj']))
        head = nn.Linear(16, 1)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        model.eval()
        with torch.no_grad():
            old, old_value = policy_stats(model, head, ids, 3, .6)
            with model.disable_adapter():
                ref, _ = policy_stats(model, head, ids, 3, .6)
            full = model(ids, use_cache=False).logits[0, 2:5]
            expected = torch.log_softmax(full / .6, -1).gather(-1, ids[0, 3:, None]).squeeze(-1)
            torch.testing.assert_close(old, expected)
            torch.testing.assert_close(ref, old)
        frozen = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
        opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad] + list(head.parameters()), lr=.01)
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
        model.enable_input_require_grads()
        model.train()
        logp, val = policy_stats(model, head, ids, 3, .6)
        torch.testing.assert_close(logp, old)
        policy, value, _, _ = ppo_losses(logp, old, val, old_value,
                                      torch.ones(3), old_value + 1)
        (policy + .5 * value).backward()
        self.assertGreater(sum(float(p.grad.abs().sum()) for p in model.parameters()
                               if p.requires_grad and p.grad is not None), 0)
        opt.step()
        model.eval()
        with torch.no_grad():
            new, _ = policy_stats(model, head, ids, 3, .6)
            self.assertFalse(torch.allclose(new, old))
            with model.disable_adapter():
                ref_after, _ = policy_stats(model, head, ids, 3, .6)
            torch.testing.assert_close(ref_after, ref)
        for name, parameter in model.named_parameters():
            if name in frozen:
                torch.testing.assert_close(parameter, frozen[name])
        with tempfile.TemporaryDirectory() as directory:
            model.save_pretrained(directory)
            # 동일한 원본 가중치에서 어댑터 저장·복구 결과를 비교한다.
            restored_base = Qwen2ForCausalLM(config)
            restored_base.load_state_dict(model.get_base_model().state_dict(), strict=False)
            # PEFT 포장 이름을 벗겨 실제 원본 선형층 가중치를 가져온다.
            original_state = {k.replace('.base_layer.', '.'): v for k, v in
                              model.get_base_model().state_dict().items() if 'lora_' not in k}
            restored_base.load_state_dict(original_state, strict=True)
            restored = PeftModel.from_pretrained(restored_base, directory).eval()
            with torch.no_grad():
                restored_logp, _ = policy_stats(restored, head, ids, 3, .6)
            torch.testing.assert_close(restored_logp, new)

    def test_gpu_guard(self):
        with patch.dict(os.environ, {}, clear=True), contextlib.redirect_stderr(io.StringIO()):
            with self.assertRaises(SystemExit):
                parse_args([])


if __name__ == '__main__':
    unittest.main()
