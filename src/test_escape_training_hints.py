"""힌트 노출 제한·평가 분리·시간 제한 bootstrap과 에피소드 리셋을 CPU에서 검증한다."""

import contextlib
import io
import os
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from escape_training_hints import TrainingHints, reference_key, weak_hint
import train_escape_ppo_qwen35 as trainer

GAME = trainer.runner.REPO_DIR / 'data/game1-1-easy.yaml'
REFERENCE = trainer.runner.REPO_DIR / 'data/reference/key_log_1-1.txt'


def score(progress=0, tools=None):
    return dict(new_tools=tools or [], new_progress_count=progress, actual_escape=False)


def no_effect():
    return dict(action='move(1)', scene_before='living room', action_targets=[])


class HintTests(unittest.TestCase):
    def test_threshold_window_repeat_and_progress_reset(self):
        hints = TrainingHints(REFERENCE, 50, 10)
        for _ in range(49):
            hints.observe(no_effect(), score())
        self.assertIsNone(hints.active)
        hints.observe(no_effect(), score())
        self.assertIsNotNone(hints.active)
        for _ in range(10):
            hints.observe(no_effect(), score())
        self.assertIsNone(hints.active)
        for _ in range(40):
            hints.observe(no_effect(), score())
        self.assertIsNotNone(hints.active)
        hints.observe(dict(action='click(1)', scene_before='living room',
                           action_targets=[dict(name='telephone cabinet')]), score(1))
        self.assertIsNone(hints.active)
        self.assertEqual(hints.stalled, 0)
        self.assertIn(reference_key(hints.reference[0]), hints.completed)
        for _ in range(50):
            hints.observe(no_effect(), score())
        self.assertEqual(hints.active['reference_index'], 1)

    def test_weak_hints_do_not_include_password_action_or_tool_pair(self):
        examples = [
            dict(position='left cabinet close-up', action_answer='input(4713, safe)'),
            dict(position='telephone cabinet close-up', action_answer='apply(hairpin, drawer)'),
            dict(position='living room', action_answer='craft(battery, flashlight)'),
        ]
        for entry in examples:
            text = weak_hint(entry, 0)['text']
            self.assertNotRegex(text, r'\b(?:input|apply|craft|click)\(')
            self.assertNotIn('4713', text)
            self.assertNotIn('hairpin', text)
            self.assertNotIn('battery', text)
        self.assertIn('safe', weak_hint(examples[0], 0)['text'])

    def test_craft_order_and_consumed_tool_completion(self):
        hints = TrainingHints(REFERENCE)
        hints.observe(dict(action='craft(1, 2)', scene_before='dining room and kitchen',
                           action_targets=[dict(name='flashlight'), dict(name='battery')]), score(1))
        entry = next(e for e in hints.reference if e['action_answer'] == 'craft(battery, flashlight)')
        self.assertIn(reference_key(entry), hints.completed)
        hints.observe(dict(action='click(3)', scene_before='telephone cabinet close-up',
                           action_targets=[dict(name='hairpin')]), score(tools=['hairpin']))
        entry = next(e for e in hints.reference if e['action_answer'] == 'click(hairpin)')
        # 이후 가방에서 도구가 사라져도 획득 완료 기록은 남는다.
        self.assertIn(reference_key(entry), hints.completed)

    def test_training_prompt_hint_and_fresh_evaluation_have_separate_state(self):
        episode = trainer.Episode(GAME, hint_stuck_turns=1, hint_window_turns=1)
        episode.hints.observe(no_effect(), score())
        args = SimpleNamespace(memory=10, context_limit=4096, max_new_tokens=256)
        with patch.object(trainer.runner, 'prepare_inputs', return_value=([], 'prompt', {}, 0)) as prepare:
            episode.inputs(None, args)
            self.assertIn('Training hint:', prepare.call_args.args[1])
            self.assertNotIn('click(telephone cabinet)', prepare.call_args.args[1])
        fresh = trainer.Episode(GAME)
        self.assertIsNone(fresh.hints)
        self.assertEqual(fresh.history, [])
        self.assertFalse(fresh.summary()['received_hint'])

    def test_evaluate_ignores_training_hint_settings(self):
        args = SimpleNamespace(eval_seeds=[101, 202], eval_turns=2,
                               hint_stuck_turns=1, hint_window_turns=1)
        def collect(model, head, tokenizer, generation, episode, *unused):
            self.assertIsNone(episode.hints)
            episode.turn += 1
        with patch.object(trainer, 'collect_turn', side_effect=collect):
            summaries = trainer.evaluate(None, None, None, None, args, Mock(), GAME, 'after')
        self.assertEqual([s['turns'] for s in summaries], [2, 2])
        self.assertTrue(all(s['hint_count'] == 0 for s in summaries))


class EpisodeBoundaryTests(unittest.TestCase):
    @staticmethod
    def sample(reward, terminal=False, **extra):
        return dict(old_log_probs=torch.zeros(1), ref_log_probs=torch.zeros(1),
                    old_values=torch.zeros(1), reward=reward, terminal=terminal, **extra)

    def test_timeout_bootstraps_before_reset_without_next_episode_reward(self):
        args = SimpleNamespace(kl_coef=0., gamma=.9, gae_lambda=1.)
        samples = [self.sample(1., truncated=True, timeout_value=2.), self.sample(100., terminal=True)]
        trainer.prepare_advantages(samples, 999., args)
        torch.testing.assert_close(samples[0]['returns'], torch.tensor([2.8]))
        torch.testing.assert_close(samples[1]['returns'], torch.tensor([100.]))
        self.assertEqual(samples[0]['reward'], 1.)
        self.assertFalse(samples[0]['terminal'])

    def test_actual_escape_has_no_bootstrap(self):
        args = SimpleNamespace(kl_coef=0., gamma=.9, gae_lambda=1.)
        samples = [self.sample(10., terminal=True), self.sample(100., terminal=True)]
        trainer.prepare_advantages(samples, 999., args)
        torch.testing.assert_close(samples[0]['returns'], torch.tensor([10.]))

    def test_plain_rollout_retains_legacy_math(self):
        args = SimpleNamespace(kl_coef=.01, gamma=.99, gae_lambda=.95)
        new = [self.sample(.2), self.sample(-.05)]
        old = [self.sample(.2), self.sample(-.05)]
        trainer.prepare_advantages(new, .4, args)
        trainer.prepare_legacy_advantages(old, .4, args)
        for a, b in zip(new, old):
            torch.testing.assert_close(a['returns'], b['returns'])
            torch.testing.assert_close(a['advantages'], b['advantages'])

    def test_rollout_resets_game_and_hint_state_mid_batch(self):
        args = SimpleNamespace(episode_turns=2, rollout_turns=5, hint_stuck_turns=1,
                               hint_window_turns=1, seed=42)
        episode = trainer.new_training_episode(GAME, args, 0)
        seen, finished = [], []
        def collect(model, head, tokenizer, generation, current, *unused, **kwargs):
            seen.append((current.episode_id, current.turn, len(current.history)))
            current.turn += 1
            current.history.append({})
            return self.sample(1.)
        def bootstrap(model, head, tokenizer, current, unused):
            self.assertEqual(current.turn, 2)
            return 2. + current.episode_id
        with patch.object(trainer, 'collect_turn', side_effect=collect), \
             patch.object(trainer, 'bootstrap_value', side_effect=bootstrap):
            samples, current = trainer.collect_training_rollout(
                None, None, None, None, episode, args, Mock(), GAME, 0, finished)
        self.assertEqual(seen, [(0, 0, 0), (0, 1, 1), (1, 0, 0), (1, 1, 1), (2, 0, 0)])
        self.assertEqual([s['truncated'] for s in samples], [False, True, False, True, False])
        self.assertEqual(samples[1]['timeout_value'], 2.)
        self.assertEqual(samples[3]['timeout_value'], 3.)
        self.assertEqual(len(finished), 2)
        self.assertEqual(current.episode_id, 2)
        self.assertIsNone(current.hints.active)

    def test_hint_smoke_exercises_reset_and_invalid_options_fail(self):
        with patch.dict(os.environ, {'SLURM_JOB_ID': 'cpu_test'}):
            args = trainer.parse_args(['--hint_stuck_turns', '50', '--smoke'])
            self.assertEqual((args.rollout_turns, args.episode_turns), (8, 4))
            self.assertEqual((args.hint_stuck_turns, args.hint_window_turns), (1, 1))
            with contextlib.redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                trainer.parse_args(['--episode_turns', '-1'])


if __name__ == '__main__':
    unittest.main()
