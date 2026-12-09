"""CPU checks. Set ESCAPE_BASE_MODEL and ESCAPE_BUNDLES to test real local assets."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
import escape_eval_bundle as metadata
import evaluate_escape as runner


class MetadataTests(unittest.TestCase):
    def test_defaults_and_overrides(self):
        args, expected, changed = runner.parse_args(['--baseline', '--base_model_path', '/model', '--output_dir', '/results'])
        self.assertEqual(args.seeds, [1601, 1602, 1603, 1604])
        self.assertEqual(args.turns, 2048)
        self.assertEqual(changed, {})
        args, _, changed = runner.parse_args(['--baseline', '--base_model_path', '/model', '--output_dir', '/results', '--turns', '2'])
        self.assertEqual(changed, {'turns': 2})

    def test_reject_duplicate_seeds(self):
        with self.assertRaises(ValueError):
            runner.parse_args(['--baseline', '--base_model_path', '/m', '--output_dir', '/r', '--seeds', '1', '1'])

    def test_revision_unknown_and_conflict(self):
        expected = metadata.profile()
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            config = copy.deepcopy(expected['model_config'])
            config.pop('_commit_hash', None)
            config['text_config'].pop('_commit_hash', None)
            (root/'config.json').write_text(json.dumps(config))
            (root/'model.safetensors').touch()  # Presence test only; no inference claim.
            result = metadata.check_local_model(root, expected)
            self.assertEqual(result['revision_status'], 'unverified')
            self.assertFalse(result['weights_sha256_verified'])
            config['_commit_hash'] = 'wrong-revision'
            (root/'config.json').write_text(json.dumps(config))
            with self.assertRaisesRegex(ValueError, 'revision conflict'):
                metadata.check_local_model(root, expected)

    def test_relative_index_cannot_follow_absolute_provenance(self):
        with self.assertRaises(ValueError):
            metadata.safe_relative(Path('/tmp'), '/mnt/nas/some_training_state')
        with self.assertRaises(ValueError):
            metadata.safe_relative(Path('/tmp'), '../training.pt')


@unittest.skipUnless(os.environ.get('ESCAPE_BASE_MODEL') and os.environ.get('ESCAPE_BUNDLES'), 'local evaluation assets not specified')
class LocalAssetTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import torch
        torch.set_num_threads(2)
        cls.base = os.environ['ESCAPE_BASE_MODEL']
        cls.bundles = Path(os.environ['ESCAPE_BUNDLES'])
        cls.expected = metadata.profile()
        cls.runs = {}
        for method in ('baseline', 'ppo', 'sft', 'sft_gail_ppo'):
            option = ['--baseline'] if method == 'baseline' else ['--bundle', str(cls.bundles/method)]
            args, _, _ = runner.parse_args(option + ['--base_model_path', cls.base, '--output_dir', '/tmp/unused', '--check'])
            # Refuse all historical NAS reads. Importing installed packages is allowed.
            real_open = io.open
            def guarded(file, *a, **kw):
                if isinstance(file, (str, os.PathLike)):
                    name = os.fspath(file)
                    if name.startswith('/mnt/nas/') or ('/RL_Project/' in name and '/RL_Project/qwen35_env/' not in name) or Path(name).name in ('training.pt', 'integrity.json', 'verification.json'):
                        raise AssertionError('Historical path accessed: ' + name)
                return real_open(file, *a, **kw)
            with patch('io.open', guarded), patch('builtins.open', guarded), contextlib.redirect_stdout(io.StringIO()):
                cls.runs[method] = runner.preflight(args, cls.expected)

    def test_all_policies_and_exact_prompt_tokens(self):
        first = self.runs['baseline'][-1]
        for method, values in self.runs.items():
            with self.subTest(method=method):
                self.assertEqual(values[-1], first)
                self.assertEqual(len(values[2]), 12)
                self.assertTrue(values[6]['matches_report'])
                for mode, rows in values[-1].items():
                    self.assertEqual(len(rows), 3)
                    self.assertTrue(all(row['thinking'] == (mode == 'on') for row in rows))
                    self.assertTrue(all(row['max_new_tokens'] == (4192 if mode == 'on' else 256) for row in rows))

    def test_missing_adapter_and_prompt_conflict_fail(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)/'bundle'
            shutil.copytree(self.bundles/'ppo', root)
            file = root/'evaluation_manifest.json'
            value = json.loads(file.read_text())
            value['instruction_by_mode']['off'] += 'CHANGED'
            file.write_text(json.dumps(value))
            with self.assertRaisesRegex(ValueError, 'instruction_by_mode'):
                metadata.read_bundle(root, self.expected)
            shutil.copyfile(self.bundles/'ppo'/'evaluation_manifest.json', file)
            (root/'adapter'/'adapter_model.safetensors').unlink()
            with self.assertRaisesRegex(ValueError, 'Missing file'):
                metadata.read_bundle(root, self.expected)

    def test_independent_sampling_order(self):
        import torch
        entry = self.runs['baseline'][0]
        seeds = [b.generator_seed for b in self.runs['baseline'][2][:3]]
        logits = torch.tensor([[1., 2., 3., 4.]] * 3)
        def samples(order):
            generators = [torch.Generator().manual_seed(seeds[i]) for i in order]
            sampler = entry.batch.IndependentSampler(generators, .7, [99])
            return torch.stack([sampler(None, logits).argmax(-1) for _ in range(30)])
        forward, reverse = samples([0, 1, 2]), samples([2, 1, 0])
        self.assertTrue(torch.equal(forward, reverse[:, [2, 1, 0]]))
        self.assertGreater(len(forward.unique()), 1)

    def test_deadline_error_and_interrupt_summary(self):
        import time
        import torch
        from types import SimpleNamespace
        entry, cfg, branches, tokenizer, *_ = self.runs['baseline']
        args = SimpleNamespace(games=list(entry.GAMES), turns=2048, soft_minutes=1., hard_minutes=2.)
        real_generator = torch.Generator
        cases = [(TimeoutError(), 'soft_time_limit'),
                 (entry.batch.GenerationDeadline(), 'generation_time_limit'),
                 (KeyboardInterrupt(), 'interrupted'),
                 (ValueError('test failure'), 'error')]
        for raised, reason in cases:
            with self.subTest(reason=reason), patch.object(entry, 'gpu_smoke', side_effect=raised), \
                    patch.object(entry.base.runner, 'make_generation_config', return_value=SimpleNamespace(to_dict=lambda: {})), \
                    patch('torch.Generator', side_effect=lambda **kw: real_generator()):
                report, error = runner.evaluate(entry, None, tokenizer, copy.deepcopy(branches), cfg, args, time.monotonic(), lambda *a, **kw: None)
                self.assertEqual(report['reason'], reason)
                self.assertEqual(report['training_updates'], 0)
                self.assertEqual(report['total_environment_turns'], 0)
                self.assertTrue(all(row['status'] == ('censored_error' if reason == 'error' else 'censored_time') for row in report['evaluations']))
                self.assertEqual(error is not None, reason == 'error')

    def test_legacy_environment_regressions(self):
        # Existing solution, memo, hint, isolation and terminal tests, with explicit local tokenizer.
        import test_escape_batch_scenarios as legacy
        entry = self.runs['baseline'][0]
        suite = unittest.defaultTestLoader.loadTestsFromTestCase(legacy.BatchScenarioTests)
        with patch.object(entry.base.goal, 'verified_snapshot', return_value=self.base), contextlib.redirect_stdout(io.StringIO()):
            result = unittest.TextTestRunner(stream=io.StringIO()).run(suite)
        self.assertTrue(result.wasSuccessful(), str(result.errors) + str(result.failures))
        self.assertGreater(result.testsRun, 0)


if __name__ == '__main__':
    unittest.main()
