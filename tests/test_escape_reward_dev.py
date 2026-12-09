"""dev 분할 경계의 bootstrap·정책 분기 재개·순차 제출 의존성을 검증한다."""

import copy
import json
import os
from pathlib import Path
import random
import subprocess
import sys
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch

import escape_ppo_resume as resume
import train_escape_ppo_qwen35 as trainer
import test_escape_ppo_resume as fixtures


class SegmentTests(unittest.TestCase):
    def test_policy_initialized_run_can_resume_without_reinitializing(self):
        previous = fixtures.manifest()
        previous['settings'].update(init_policy='/parent/checkpoint_064', segment_reset_end=True)
        current = copy.deepcopy(previous)
        current['settings']['init_policy'] = None
        resume.validate_manifest(previous, current)
        current['reward']['progress'] = 99
        with self.assertRaises(ValueError):
            resume.validate_manifest(previous, current)

    def test_segment_cut_bootstraps_and_cuts_trace(self):
        args = SimpleNamespace(episode_turns=512, rollout_turns=2, hint_stuck_turns=0,
                               hint_window_turns=10, seed=42, kl_coef=0., gamma=.9, gae_lambda=1.)
        game = trainer.runner.REPO_DIR / 'data/game1-1-easy.yaml'
        episode = trainer.new_training_episode(game, args, 0)
        def collect(model, head, tokenizer, generation, episode, *unused, **kwargs):
            episode.turn += 1
            return dict(reward=1., terminal=False, old_log_probs=torch.zeros(1),
                        ref_log_probs=torch.zeros(1), old_values=torch.zeros(1))
        with patch.object(trainer, 'collect_turn', side_effect=collect), \
                patch.object(trainer, 'bootstrap_value', return_value=2.) as bootstrap:
            samples, _ = trainer.collect_training_rollout(
                None, None, None, None, episode, args, Mock(), game, 0, [], end_segment=True)
        self.assertFalse(samples[0]['truncated'])
        self.assertTrue(samples[-1]['segment_truncated'])
        self.assertTrue(samples[-1]['truncated'])
        bootstrap.assert_called_once()
        trainer.prepare_advantages(samples, 999., args)
        torch.testing.assert_close(samples[-1]['returns'], torch.tensor([2.8]))

    def test_segment_checkpoint_requires_explicit_final_boundary(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            checkpoint = root / 'checkpoint_001'
            checkpoint.mkdir()
            metadata = fixtures.manifest()
            metadata['settings'].update(episode_turns=512, segment_reset_end=True,
                                        init_policy='/parent/checkpoint_064')
            metadata['policy_origin'] = {'checkpoint': '/parent/checkpoint_064', 'mode': 'policy_only'}
            (root / 'manifest.json').write_text(json.dumps(metadata))
            (checkpoint / 'adapter_config.json').write_text('{}')
            (checkpoint / 'adapter_model.safetensors').write_bytes(b'fixture_only')
            torch.save(dict(value_head={}, optimizer={}, update=0, torch_rng=torch.get_rng_state(),
                            cuda_rng=[], random_rng=random.getstate()), checkpoint / 'training_state.pt')
            samples = [dict(terminal=False, truncated=False, episode_turn=0, episode_id=0),
                       dict(terminal=False, truncated=True, segment_truncated=True,
                            episode_turn=1, episode_id=0)]
            torch.save(samples, root / 'rollout_001.pt')
            current = copy.deepcopy(metadata)
            current['settings']['init_policy'] = None
            _, info = resume.read_resume(checkpoint, current)
            self.assertEqual(info['boundary'], 'segment_limit')
            self.assertEqual(info['next_episode_id'], 1)
            self.assertEqual(info['policy_origin'], metadata['policy_origin'])
            metadata['settings']['updates'] = 2
            (root / 'manifest.json').write_text(json.dumps(metadata))
            with self.assertRaises(ValueError):
                resume.read_resume(checkpoint, current)


class SubmissionTests(unittest.TestCase):
    def execute_fake_submission(self, fail_at=0):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            binary = root / 'bin'
            binary.mkdir()
            sbatch = binary / 'sbatch'
            sbatch.write_text(f'#!{sys.executable}\n' + '''import json, os, pathlib, sys
root = pathlib.Path(os.environ['PPO_TEST_ROOT'])
calls = root / 'calls.jsonl'
n = len(calls.read_text().splitlines()) + 1 if calls.exists() else 1
with calls.open('a') as stream:
    stream.write(json.dumps(sys.argv[1:]) + '\\n')
if n == int(os.environ['PPO_TEST_FAIL_AT']):
    sys.exit(2)
print(400 + n)
''')
            cancel = binary / 'scancel'
            cancel.write_text(f'#!{sys.executable}\n' + '''import json, os, pathlib, sys
(pathlib.Path(os.environ['PPO_TEST_ROOT']) / 'cancel.json').write_text(json.dumps(sys.argv[1:]))
''')
            sbatch.chmod(0o755)
            cancel.chmod(0o755)
            env = dict(os.environ, PATH=str(binary) + os.pathsep + os.environ['PATH'],
                       PPO_TEST_ROOT=str(root), PPO_TEST_FAIL_AT=str(fail_at),
                       PPO_DEV_BUNDLE_ROOT=str(root / 'bundles'))
            result = subprocess.run(['bash', str(trainer.runner.PROJECT_DIR / 'submit_escape_ppo_reward_dev.sh')],
                                    env=env, text=True, capture_output=True)
            calls = [json.loads(line) for line in (root / 'calls.jsonl').read_text().splitlines()]
            canceled = json.loads((root / 'cancel.json').read_text()) if (root / 'cancel.json').exists() else []
            records = next((root / 'bundles').glob('*/jobs.tsv')).read_text()
            return result, calls, canceled, records

    def test_four_segments_are_serial_with_success_dependencies(self):
        result, calls, canceled, records = self.execute_fake_submission()
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(len(calls), 4)
        self.assertFalse(any(arg.startswith('--dependency') for arg in calls[0]))
        for index in range(1, 4):
            self.assertIn(f'--dependency=afterok:{400 + index}', calls[index])
        self.assertTrue(all('--kill-on-invalid-dep=yes' in call for call in calls))
        self.assertEqual([(call[-3], call[-2]) for call in calls],
                         [('base', '1'), ('base', '2'), ('loop', '1'), ('loop', '2')])
        self.assertEqual(len(records.splitlines()), 5)
        self.assertEqual(canceled, [])

    def test_failed_submission_cancels_only_jobs_from_this_bundle(self):
        result, calls, canceled, _ = self.execute_fake_submission(fail_at=3)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(len(calls), 3)
        self.assertEqual(canceled, ['401', '402'])


if __name__ == '__main__':
    unittest.main()
