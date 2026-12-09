"""순환 감점의 예외, 힌트 평가, 새 보상 실험의 정책 초기화를 검증한다."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

from escape_loop_reward import LoopRewardTracker, world_signature
from escape_rewards import RewardTracker
from escape_ppo_resume import read_policy_origin, restore_adapter, validate_manifest
import train_escape_ppo_qwen35 as trainer
import test_escape_ppo_resume as fixtures

GAME = trainer.runner.REPO_DIR / 'data/game1-1-easy.yaml'


class LoopTests(unittest.TestCase):
    def setUp(self):
        self.episode = trainer.Episode(GAME)
        self.game = self.episode.game
        self.tracker = LoopRewardTracker(self.game)

    def move(self, scene, tracker=None):
        self.game.describe()
        index = next(i for i, value in self.game.action_cache.items()
                     if value[0] == 'scene' and value[-1] == scene)
        result = trainer.runner.react_to_output(self.game, f'Action: move({index})')
        self.assertEqual(result['action_outcome'], 'move')
        return (tracker or self.tracker).score(self.game, result)

    def loop(self, tracker=None):
        return [self.move(scene, tracker) for scene in ['bedroom', 'living room'] * 3]

    def test_third_arrival_penalized_only_after_free_exploration(self):
        scored = self.loop()
        self.assertEqual([s['reward'] for s in scored], [0, 0, 0, 0, -.02, -.02])
        self.assertEqual(scored[4]['loop_visits'], 3)
        self.assertEqual(self.tracker.loop_count, 2)

    def test_baseline_detects_same_loop_without_penalty(self):
        tracker = LoopRewardTracker(self.game, penalty=0)
        scored = self.loop(tracker)
        self.assertTrue(all(s['reward'] == 0 for s in scored))
        self.assertEqual(tracker.loop_count, 2)

    def test_nonmove_not_penalized_and_old_visits_expire(self):
        self.loop()
        for _ in range(12):
            scored = self.tracker.score(self.game, dict(action_outcome='no_effect', error_type=None))
            self.assertEqual(scored['reward'], 0)
        self.assertEqual(self.move('bedroom')['reward'], 0)

    def test_new_scene_clears_loop_memory(self):
        self.loop()
        self.assertEqual(self.move('dining room and kitchen')['reward'], 0)
        self.assertEqual(self.move('living room')['reward'], 0)

    def test_real_progress_and_tool_change_clear_memory(self):
        self.loop()
        self.game.describe()
        index = next(i for i, value in self.game.action_cache.items()
                     if value[-1] == 'telephone cabinet')
        result = trainer.runner.react_to_output(self.game, f'Action: click({index})')
        scored = self.tracker.score(self.game, result)
        self.assertEqual(scored['reward'], .2)
        self.assertTrue(scored['loop_state_changed'])
        self.assertEqual(self.move('bedroom')['reward'], 0)
        # 수집된 도구 및 조합 전후 상태도 위치와 무관하게 서명을 바꾼다.
        from env.tool import Tool
        tool = Tool(dict(name='fixture', states=[dict(desc='unused', wait_for=['part'])]))
        trainer.runner.global_vars.bag.add_tool(tool)
        scored = self.tracker.score(self.game, dict(action_outcome='progress', error_type=None))
        self.assertEqual(scored['reward'], .1)
        before = world_signature(self.game)
        tool.delete_wait_for('part')
        self.assertNotEqual(before, world_signature(self.game))
        self.assertEqual(self.move('living room')['reward'], 0)

    def test_partial_puzzle_progress_changes_signature_without_state_number(self):
        item = self.game.scenes['mirror close-up'].items['mirror']['item']
        before = world_signature(self.game)
        item.states[0]['transitions'][0]['wait_for'].pop()
        self.assertEqual(item.current_state, 0)
        self.assertNotEqual(before, world_signature(self.game))

    def test_reward_matches_legacy_when_not_looping_and_invalid_once(self):
        legacy = RewardTracker(self.game)
        for outcome, error in [('no_effect', None), ('target_error', 'target_error')]:
            result = dict(action_outcome=outcome, error_type=error)
            expected = legacy.score(self.game, result)
            scored = self.tracker.score(self.game, result)
            self.assertEqual(scored['reward'], expected['reward'])
            self.assertEqual(scored['reward_components']['loop'], 0)
        fresh = LoopRewardTracker(self.game)
        self.assertEqual(fresh.loop_count, 0)
        self.assertEqual(len(fresh.arrivals), 1)


class EvaluationHintTests(unittest.TestCase):
    def test_evaluation_hint_controller_advances_without_training(self):
        episode = trainer.Episode(GAME, hint_stuck_turns=1, hint_window_turns=1, eval_hints=True)
        class Inputs(dict):
            def to(self, device):
                return self
        inputs = Inputs(input_ids=torch.tensor([[3, 4]]))
        episode.inputs = Mock(return_value=('observation', [], 'prompt', inputs, 0))
        model, tokenizer = Mock(), Mock()
        model.generate.return_value = torch.tensor([[3, 4, 1, 2]])
        tokenizer.decode.return_value = 'Action: move(999)'
        logs = []
        with contextlib.redirect_stdout(io.StringIO()):
            for _ in range(3):
                episode.game.describe()
                trainer.collect_turn(model, None, tokenizer,
                    SimpleNamespace(eos_token_id=[2], max_new_tokens=64), episode, SimpleNamespace(),
                    lambda event, **fields: logs.append((event, fields)), 'before', 101)
        self.assertGreater(episode.hint_turns_seen, 0)
        self.assertTrue(any(event == 'hint' and data['phase'] == 'before' for event, data in logs))
        self.assertTrue(all('reward' not in entry for entry in episode.history))

    def test_eval_seeds_have_fresh_hint_and_reward_state(self):
        args = SimpleNamespace(eval_seeds=[101, 202], eval_turns=2, eval_hints=True,
                               hint_stuck_turns=50, hint_window_turns=10, loop_tracking=True,
                               loop_penalty=-.02, loop_window=12, loop_visit_threshold=3)
        seen = []
        def collect(model, head, tokenizer, generation, episode, *unused):
            if episode.turn == 0:
                self.assertEqual(episode.hints.stalled, 0)
                self.assertEqual(episode.tracker.loop_count, 0)
                seen.append(episode)
            episode.hints.stalled += 1
            episode.turn += 1
        with patch.object(trainer, 'collect_turn', side_effect=collect):
            summaries = trainer.evaluate(None, None, None, None, args, Mock(), GAME, 'after')
        self.assertIsNot(seen[0].hints, seen[1].hints)
        self.assertTrue(all(s['evaluation_hints'] for s in summaries))


class PolicyInitTests(unittest.TestCase):
    def test_adapter_only_copy_keeps_fresh_head_optimizer_and_rng(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            metadata = fixtures.manifest()
            (root / 'manifest.json').write_text(json.dumps(metadata))
            base = fixtures.TinyPolicy()
            source, source_head, source_optimizer = fixtures.components(base)
            fixtures.step(source, source_head, source_optimizer)
            checkpoint = root / 'checkpoint_064'
            source.save_pretrained(checkpoint)
            # training_state.pt가 없어도 정책만 초기화할 수 있어야 한다.
            current = copy.deepcopy(metadata)
            current['reward']['loop_penalty'] = -.02
            info = read_policy_origin(checkpoint, current)
            self.assertEqual(info['mode'], 'policy_only')
            model, head, optimizer = fixtures.components(base)
            head_before = copy.deepcopy(head.state_dict())
            rng = torch.get_rng_state().clone()
            restore_adapter(model, checkpoint)
            torch.testing.assert_close(torch.get_rng_state(), rng)
            self.assertEqual(len(optimizer.state), 0)
            for key, value in head.state_dict().items():
                torch.testing.assert_close(value, head_before[key])
            for key, value in source.state_dict().items():
                torch.testing.assert_close(value, model.state_dict()[key])
            current['revision'] = 'wrong'
            with self.assertRaises(ValueError):
                read_policy_origin(checkpoint, current)

    def test_legacy_resume_defaults_remain_compatible_but_reward_change_fails(self):
        previous = fixtures.manifest()
        current = copy.deepcopy(previous)
        current['settings'].update(init_policy=None, eval_hints=False, loop_tracking=False,
                                   loop_penalty=0., loop_window=12, loop_visit_threshold=3)
        validate_manifest(previous, current)
        current['settings']['eval_hints'] = True
        with self.assertRaises(ValueError):
            validate_manifest(previous, current)

    def test_cli_separates_initialization_and_resume(self):
        with patch.dict(os.environ, {'SLURM_JOB_ID': 'cpu_test'}):
            args = trainer.parse_args(['--init_policy', 'checkpoint_064', '--eval_hints',
                                       '--hint_stuck_turns', '50', '--loop_penalty', '-0.02', '--smoke'])
            self.assertTrue(args.loop_tracking)
            self.assertEqual(args.eval_turns, 8)
            with contextlib.redirect_stderr(io.StringIO()):
                for flags in (['--init_policy', 'a', '--resume', 'b'], ['--eval_hints'],
                              ['--loop_penalty', '.1'], ['--loop_window', '1']):
                    with self.assertRaises(SystemExit):
                        trainer.parse_args(flags)


if __name__ == '__main__':
    unittest.main()
