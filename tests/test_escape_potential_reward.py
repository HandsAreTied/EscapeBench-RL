"""목표 보상 정산·실제 환경 비용·분할 logprob/gradient의 CPU 검증."""
from contextlib import redirect_stdout
import io
import tempfile
import time
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
from torch import nn

from escape_potential_reward import PotentialRewardConfig, reward_transition
import train_escape_ppo_qwen35_9b_potential as app
from test_escape_ppo_qwen35_9b import tiny_model


class RewardTests(unittest.TestCase):
    def setUp(self):
        self.cfg = PotentialRewardConfig()

    def test_proposed_values_and_no_double_counting(self):
        transition = lambda a, b, terminal=False, repeat=False: reward_transition(
            a, b, 24, terminal, repeat, self.cfg)
        self.assertAlmostEqual(transition(12, 13)['reward'], .2067916666666667)
        self.assertAlmostEqual(transition(12, 12)['reward'], -.0015)
        self.assertAlmostEqual(transition(12, 12, repeat=True)['reward'], -.0025)
        self.assertAlmostEqual(transition(23, 24, terminal=True)['reward'], 5.207333333333333)
        self.assertEqual(set(transition(0, 1)['reward_components']),
                         {'escape', 'potential', 'step_cost', 'repeat_no_effect'})

    def test_complete_discounted_return_and_truncation_boundary(self):
        stages = [0, 1, 1, 2, 3]
        rows = [reward_transition(a, b, 3, i == 3, i == 1, self.cfg)
                for i, (a, b) in enumerate(zip(stages, stages[1:]))]
        total = sum(self.cfg.gamma**i * r['reward'] for i, r in enumerate(rows))
        goal = self.cfg.gamma**3 * 10
        cost = sum(self.cfg.gamma**i * .001 for i in range(4)) + self.cfg.gamma * .001
        self.assertAlmostEqual(total, goal-cost)
        cut = reward_transition(2, 2, 3, False, False, self.cfg)
        self.assertAlmostEqual(cut['potential_after'], 10/3)
        # 연속 과제의 shaped critic = 원래 critic - Phi. 경계 bootstrap까지 같은 return.
        unshaped_value = 7.
        shaped_target = cut['reward'] + self.cfg.gamma*(unshaped_value-cut['potential_after'])
        self.assertAlmostEqual(shaped_target, -.001+self.cfg.gamma*unshaped_value-cut['potential_before'])

    def test_invalid_counts_and_config_rejected(self):
        for before, after, total in [(3, 2, 3), (0, 4, 3), (0, 0, 0)]:
            with self.assertRaises(ValueError):
                reward_transition(before, after, total, False, False, self.cfg)
        with self.assertRaises(ValueError):
            PotentialRewardConfig(gamma=float('nan'))


class IntegrationTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer = app.base.AutoTokenizer.from_pretrained(
            app.base.goal.verified_snapshot(), local_files_only=True)

    def test_real_memo_and_format_error_cost_without_history_reward_leak(self):
        args = app.parse_args(['--check'])
        cfg = app.base.settings(2048, 0)
        with app.isolated_protocol(args), redirect_stdout(io.StringIO()):
            branches = app.entry.make_branches(app.ppo.TRAIN_GAMES, [2701], cfg)
            for b in branches:
                events = []
                for output in ['Plan: Recall clues.\nAction: memo()', 'invalid output']:
                    prepared = b.prepare(self.tokenizer, cfg)
                    decoded = dict(raw_output=output, output_without_eos=output,
                                   stopped_on_eos=True, stop_token_id=0, generation_truncated=False)
                    row = b.commit(prepared, decoded, [1], 0., lambda event, **kw: events.append(kw))
                    self.assertAlmostEqual(row['reward'], -.001)
                    self.assertFalse(row['repeat_detected'])
                    self.assertEqual(row['potential_after'], 0.)
                self.assertEqual(b.episode.turn, 2)
                self.assertAlmostEqual(b.episode.total_reward, -.002)
                self.assertEqual(len(events), 2)
                self.assertNotIn('reward_components', b.episode.history[-1])
                self.assertEqual(b.episode.hints.stalled, 2)

    def test_streamed_logprobs_values_and_gradients_match_original(self):
        torch.manual_seed(9)
        model, _ = app.original.lora.attach_lora(tiny_model(), 2)
        model.eval()
        head = nn.Linear(32, 1)
        ids = torch.tensor([[1, 2, 3, 4, 5, 6]])
        old_lp, old_v = app.ppo.policy_stats(model, head, ids, 3)
        (-old_lp.mean()+old_v.square()).backward()
        grads = {n: p.grad.clone() for n, p in model.named_parameters() if p.grad is not None}
        head_grad = head.weight.grad.clone()
        model.zero_grad(set_to_none=True)
        head.zero_grad(set_to_none=True)
        new_lp, new_v = app.policy_stats(model, head, ids, 3)
        torch.testing.assert_close(new_lp, old_lp)
        torch.testing.assert_close(new_v, old_v)
        (-new_lp.mean()+new_v.square()).backward()
        for n, p in model.named_parameters():
            if n in grads:
                torch.testing.assert_close(p.grad, grads[n], atol=1e-6, rtol=1e-5)
        torch.testing.assert_close(head.weight.grad, head_grad)

    def test_new_protocol_does_not_mutate_legacy_functions(self):
        before = (app.entry.ScenarioBranch, app.ppo.policy_stats, app.ppo.PROTOCOL)
        with app.isolated_protocol(app.parse_args(['--check'])):
            self.assertEqual(app.ppo.PROTOCOL, app.PROTOCOL)
        self.assertEqual(before, (app.entry.ScenarioBranch, app.ppo.policy_stats, app.ppo.PROTOCOL))


class SingleTrajectoryTests(unittest.TestCase):
    def run_trajectory(self, escape_at=None):
        args = app.parse_args(['--check', '--single_trajectory', '--episode_turns', '8',
                              '--rounds', '4', '--updates', '2'])
        cfg = app.base.settings(8, 0)
        branch = SimpleNamespace(id='game1-1-easy_2701', game_name='game1-1-easy', steps=[],
                                 episode=SimpleNamespace(turn=0, episode_id=0))
        branch.finished = lambda cap: branch.episode.turn >= cap or bool(
            branch.steps and branch.steps[-1]['actual_escape'])
        branch.prepare = lambda *a: dict(ids=[1], selected=SimpleNamespace(thinking=False))
        branch.result = lambda *a: dict(actual_escape=branch.steps[-1]['actual_escape'])
        saved, updates, events = [], [], []

        def collect(*a):
            turn = branch.episode.turn
            branch.episode.turn += 1
            terminal = branch.episode.turn == escape_at
            branch.steps.append(dict(actual_escape=terminal))
            sample = dict(game=branch.game_name, branch_id=branch.id, episode_id=0, turn=turn,
                terminal=terminal, truncated=branch.episode.turn==8 and not terminal,
                reward=-.001, reward_components={'step_cost': -.001}, old_value=0.,
                old_log_probs=torch.zeros(2), ref_log_probs=torch.zeros(2), thinking=False)
            if sample['truncated']:
                sample['timeout_value'] = 5.
            return [sample]

        def update(model, head, optimizer, samples, *a, **kw):
            updates.append([dict(s) for s in samples])
            return dict(optimizer_steps=1, adapter_delta_l2=.1)

        def save(root, model, head, optimizer, branches, manifest, runtime):
            saved.append((runtime['phase'], runtime['update'], len(runtime['samples'])))
            return root/'checkpoint'

        with tempfile.TemporaryDirectory() as directory, redirect_stdout(io.StringIO()), \
             patch.object(app.original, 'consume_batch', side_effect=collect), \
             patch.object(app.original, 'fingerprints', return_value={}), \
             patch.object(app.ppo, 'save_training', side_effect=save), \
             patch.object(app.ppo, 'input_value', return_value=5.), \
             patch.object(app.ppo, 'update_policy', side_effect=update):
            report = app.train_single(None, None, None, None, None, [branch], cfg, args,
                Path(directory), {}, dict(update=0, total_turns=0, samples=[], phase='collect'),
                lambda event, **kw: events.append((event, kw)), time.monotonic())
        return report, updates, saved

    def test_one_episode_across_updates_and_timeout_bootstrap(self):
        report, updates, saved = self.run_trajectory()
        self.assertEqual((report['total_train_turns'], report['completed_updates']), (8, 2))
        self.assertEqual(report['environment_resets'], 0)
        self.assertEqual([[s['turn'] for s in u] for u in updates], [[0,1,2,3], [4,5,6,7]])
        self.assertTrue(updates[-1][-1]['truncated'])
        self.assertAlmostEqual(updates[-1][-1]['return'], -.001+.9998*5)
        self.assertIn(('ready', 1, 4), saved)

    def test_escape_updates_partial_batch_without_reset(self):
        report, updates, _ = self.run_trajectory(escape_at=3)
        self.assertEqual(report['reason'], 'escaped')
        self.assertEqual((report['total_train_turns'], report['completed_updates']), (3, 1))
        self.assertEqual(len(updates[0]), 3)
        self.assertTrue(updates[0][-1]['terminal'])
        self.assertAlmostEqual(updates[0][-1]['return'], -.001)

    def test_single_mode_rejects_multiple_seeds_and_mismatched_budget(self):
        from contextlib import redirect_stderr
        for flags in (['--train_seeds','2701','2702'], ['--episode_turns','7']):
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                app.parse_args(['--check','--single_trajectory','--episode_turns','8',
                                '--rounds','4','--updates','2']+flags)


if __name__ == '__main__':
    unittest.main()
