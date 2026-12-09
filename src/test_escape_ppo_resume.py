"""GPU·4B 모델 없이 저장/복원 후 다음 AdamW 업데이트의 일치를 검증한다."""

import contextlib
import copy
import io
import json
import os
from pathlib import Path
import random
import tempfile
import unittest
from unittest.mock import patch

import torch
from torch import nn
from peft import LoraConfig, get_peft_model

import escape_ppo_resume as resume
import train_escape_ppo_qwen35 as trainer


class TinyPolicy(nn.Module):
    def __init__(self):
        super().__init__()
        self.projection = nn.Linear(3, 2)

    def forward(self, x):
        return self.projection(x)


def manifest():
    protected = ('train_escape_ppo.py', 'ppo_core.py', 'escape_rewards.py',
                 'escape_training_hints.py', 'play_escape_qwen35.py',
                 'play_escape_deepseek.py', 'qwen35_env/pyproject.toml', 'qwen35_env/uv.lock',
                 'EscapeBench/data/game1-1-easy.yaml')
    return dict(model='tiny', revision='fixed', game='fixture', instruction='fixture',
                reward={'progress': .2}, settings=dict(rollout_turns=2, episode_turns=2,
                learning_rate=.01, updates=1, eval_turns=512, eval_seeds=[101, 202],
                smoke=False), source_sha256={k: 'unchanged' for k in protected})


def components(base):
    model = get_peft_model(copy.deepcopy(base), LoraConfig(
        r=2, lora_alpha=4, lora_dropout=0., bias='none', target_modules=['projection']))
    head = nn.Linear(2, 1)
    optimizer = torch.optim.AdamW([
        dict(params=[p for p in model.parameters() if p.requires_grad], lr=.01),
        dict(params=head.parameters(), lr=.02)], eps=1e-5, weight_decay=0.)
    return model, head, optimizer


def step(model, head, optimizer):
    optimizer.zero_grad(set_to_none=True)
    prediction = head(model(torch.randn(4, 3)))
    (prediction - random.random()).square().mean().backward()
    optimizer.step()


class ResumeTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.metadata = manifest()
        (self.root / 'manifest.json').write_text(json.dumps(self.metadata))
        torch.manual_seed(17)
        random.seed(17)
        self.base = TinyPolicy()
        self.model, self.head, self.optimizer = components(self.base)
        step(self.model, self.head, self.optimizer)
        self.samples = [dict(terminal=False, truncated=False, episode_id=0, episode_turn=0),
                        dict(terminal=False, truncated=True, episode_id=0, episode_turn=1)]
        with patch.object(torch.cuda, 'get_rng_state_all', return_value=[]):
            self.checkpoint = resume.save_checkpoint(
                self.root, self.model, self.head, self.optimizer, self.samples, 0, 2)

    def test_next_update_matches_uninterrupted_training(self):
        state, info = resume.read_resume(self.checkpoint, self.metadata)
        self.assertEqual((info['completed_updates'], info['completed_train_turns'],
                          info['next_episode_id']), (1, 2, 1))
        self.assertFalse(list(self.root.glob('.*_pending')))
        # 저장 직후 연속 학습한 결과와 새 객체에서 복원한 결과를 비교한다.
        step(self.model, self.head, self.optimizer)
        model, head, optimizer = components(self.base)
        resume.restore_training(model, head, optimizer, self.checkpoint, state)
        torch.rand(13)
        random.random()  # 재개 전 평가가 난수를 소비한 상황
        with patch.object(torch.cuda, 'device_count', return_value=0), \
                patch.object(torch.cuda, 'set_rng_state_all'):
            resume.restore_rng(state)
        step(model, head, optimizer)
        for name, value in self.model.state_dict().items():
            torch.testing.assert_close(value, model.state_dict()[name], rtol=0, atol=0)
        for name, value in self.head.state_dict().items():
            torch.testing.assert_close(value, head.state_dict()[name], rtol=0, atol=0)
        expected, restored = self.optimizer.state_dict(), optimizer.state_dict()
        self.assertEqual(expected['param_groups'], restored['param_groups'])
        for index, values in expected['state'].items():
            for name, value in values.items():
                torch.testing.assert_close(value, restored['state'][index][name], rtol=0, atol=0)

    def test_legacy_checkpoint_without_counters_is_supported(self):
        path = self.checkpoint / 'training_state.pt'
        state = torch.load(path, weights_only=True)
        del state['completed_train_turns'], state['next_episode_id']
        torch.save(state, path)
        _, info = resume.read_resume(self.checkpoint, self.metadata)
        self.assertEqual(info['completed_train_turns'], 2)
        self.assertEqual(info['boundary'], 'episode_limit')

    def test_mid_episode_and_inconsistent_timeout_are_rejected(self):
        for last in (dict(terminal=False, truncated=False, episode_id=0, episode_turn=1),
                     dict(terminal=False, truncated=True, episode_id=0, episode_turn=0)):
            with self.subTest(last=last):
                torch.save([self.samples[0], last], self.root / 'rollout_001.pt')
                with self.assertRaises(ValueError):
                    resume.read_resume(self.checkpoint, self.metadata)

    def test_actual_escape_boundary_is_supported(self):
        self.samples[-1].update(terminal=True, truncated=False)
        torch.save(self.samples, self.root / 'rollout_001.pt')
        _, info = resume.read_resume(self.checkpoint, self.metadata)
        self.assertEqual(info['boundary'], 'actual_escape')

    def test_resume_of_resume_keeps_global_counters(self):
        child = self.root / 'child'
        child.mkdir()
        (child / 'manifest.json').write_text(json.dumps(self.metadata))
        samples = [{**s, 'episode_id': 1} for s in self.samples]
        with patch.object(torch.cuda, 'get_rng_state_all', return_value=[]):
            checkpoint = resume.save_checkpoint(
                child, self.model, self.head, self.optimizer, samples, 1, 4)
        _, info = resume.read_resume(checkpoint, self.metadata)
        self.assertEqual((info['completed_updates'], info['completed_train_turns'],
                          info['next_episode_id']), (2, 4, 2))

    def test_settings_and_sources_must_match(self):
        for section, key, value in [('settings', 'learning_rate', .5),
                                    ('source_sha256', 'escape_rewards.py', 'changed'),
                                    ('reward', 'progress', 100)]:
            with self.subTest(section=section):
                current = copy.deepcopy(self.metadata)
                current[section][key] = value
                with self.assertRaises(ValueError):
                    resume.validate_manifest(self.metadata, current)
        current = copy.deepcopy(self.metadata)
        current['settings'].update(updates=64, eval_turns=2, eval_seeds=[101])
        with self.assertRaises(ValueError):
            resume.validate_manifest(self.metadata, current)
        resume.validate_manifest(self.metadata, current, resume_smoke=True)
        previous = copy.deepcopy(self.metadata)
        previous['settings']['resume_smoke'] = True
        with self.assertRaises(ValueError):
            resume.validate_manifest(previous, current, resume_smoke=True)

    def test_missing_file_and_lora_mismatch_are_rejected(self):
        path = self.checkpoint / 'adapter_config.json'
        config = json.loads(path.read_text())
        config['r'] = 99
        path.write_text(json.dumps(config))
        state, _ = resume.read_resume(self.checkpoint, self.metadata)
        with self.assertRaises(ValueError):
            resume.restore_training(self.model, self.head, self.optimizer, self.checkpoint, state)
        (self.root / 'rollout_001.pt').unlink()
        with self.assertRaises(FileNotFoundError):
            resume.read_resume(self.checkpoint, self.metadata)

    def test_resume_smoke_preserves_training_settings(self):
        with patch.dict(os.environ, {'SLURM_JOB_ID': 'cpu_test'}):
            args = trainer.parse_args(['--resume', str(self.checkpoint), '--resume_smoke',
                                       '--episode_turns', '512', '--hint_stuck_turns', '50'])
            self.assertEqual((args.updates, args.rollout_turns, args.episode_turns,
                              args.hint_stuck_turns, args.max_new_tokens, args.eval_turns),
                             (1, 32, 512, 50, 256, 2))
            with contextlib.redirect_stderr(io.StringIO()):
                for flags in (['--resume_smoke'], ['--resume', 'x', '--smoke']):
                    with self.assertRaises(SystemExit):
                        trainer.parse_args(flags)


if __name__ == '__main__':
    unittest.main()
