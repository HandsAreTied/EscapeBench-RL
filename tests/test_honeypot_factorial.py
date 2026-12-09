"""4조건 국소평가의 분기·시간제한·실제 저장 재개를 CPU 대역 모델로 검사한다."""
import argparse
from contextlib import ExitStack, redirect_stdout, redirect_stderr
import copy
import io
import json
from pathlib import Path
import random
import sys
import tempfile
import time
import unittest
from unittest.mock import patch

import torch
from torch import nn
from transformers import GenerationConfig

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts'))
import run_honeypot_factorial as factorial


class FakePolicy(nn.Module):
    def __init__(self, tokenizer):
        super().__init__(); self.dummy = nn.Parameter(torch.zeros(1)); self.tokenizer = tokenizer

    def generate(self, **kwargs):
        text = ('Read the available options.</think>' if kwargs['generation_config'].max_new_tokens == 4192 else '')
        text += 'Action: memo()'
        response = self.tokenizer.encode(text, add_special_tokens=False) + [self.tokenizer.eos_token_id]
        return torch.cat((kwargs['input_ids'], torch.tensor([response])), dim=1)


class FactorialTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer = factorial.entry.AutoTokenizer.from_pretrained(
            factorial.entry.probe.goal.verified_snapshot(), local_files_only=True)
        cls.fixture, cls.parent, cls.provenance = factorial.build_fixture(cls.tokenizer)

    def prepare(self, root):
        with patch.object(factorial, 'build_fixture', return_value=(self.fixture, self.parent, self.provenance)), redirect_stdout(io.StringIO()):
            factorial.prepare(argparse.Namespace(run_dir=root, seeds=[707], tail_turns=2))
        return argparse.Namespace(run_dir=root, resume=False)

    def mock_gpu(self):
        stack = ExitStack(); model = FakePolicy(self.tokenizer)
        gen = GenerationConfig(max_new_tokens=4192, do_sample=True, temperature=.7,
            pad_token_id=self.tokenizer.pad_token_id, eos_token_id=[self.tokenizer.eos_token_id])
        for obj, name, kwargs in [
            (torch.cuda, 'is_available', dict(return_value=True)),
            (torch.cuda, 'get_device_name', dict(return_value='CPU_TEST_DOUBLE')),
            (torch.cuda, 'manual_seed_all', dict(return_value=None)),
            (factorial.storage, 'rng_state', dict(side_effect=lambda: dict(python=random.getstate(), torch=torch.get_rng_state(), cuda=[]))),
            (factorial.entry.probe.runner, 'load_text_model', dict(return_value=(model, {}))),
            (factorial.entry.probe.followup.trainer, 'attach_lora', dict(return_value=(model, []))),
            (factorial.entry.probe.followup, 'restore_adapter', dict(return_value=None)),
            (factorial.entry.probe.runner, 'make_generation_config', dict(return_value=gen)),
            (factorial.ppo, 'adapter_state', dict(side_effect=lambda m: {'dummy': m.dummy.detach().clone()})),
        ]:
            stack.enter_context(patch.object(obj, name, **kwargs))
        stack.enter_context(redirect_stdout(io.StringIO()))
        return stack

    def test_fixture_is_before_choice_and_each_branch_isolated(self):
        self.assertEqual(self.provenance['last_replayed_turn'], 521)
        for trial in factorial.CONDITIONS:
            ep = factorial.branch_episode(self.fixture, trial)
            self.assertEqual(ep.turn, 522)
            self.assertFalse(ep.game.bypass_used)
            self.assertFalse(factorial.env.actual_escape(ep.game))
            self.assertIn('MANUAL', ep.history[-1]['action'].upper())
            self.assertEqual(factorial.warning.WARNING in ep.history[-1]['feedback'], trial['warning'] == 'on')
            ep.game.bypass_used = True
        ep = factorial.storage.restore_episode(self.fixture)
        self.assertFalse(ep.game.bypass_used)
        self.assertNotIn(factorial.warning.WARNING, ep.history[-1]['feedback'])

    def test_deadline_and_signal_stop_generation(self):
        ids = torch.ones((1, 2), dtype=torch.long)
        stop = []
        guard = factorial.Deadline(time.monotonic()+60, stop)
        self.assertFalse(guard(ids, None).item())
        stop.append(10); self.assertTrue(guard(ids, None).item())
        self.assertTrue(factorial.Deadline(time.monotonic()-1, [])(ids, None).item())

    def test_limits_and_balanced_trials(self):
        trials = factorial.trials_for([707,808,909])
        self.assertEqual(len(trials), 12)
        for seed in [707,808,909]:
            self.assertEqual({x['condition'] for x in trials if x['seed']==seed}, set('ABCD'))
        for flags in [['--tail_turns','9'], ['--seeds','1','2','3','4'], ['--seeds','1','1']]:
            with redirect_stderr(io.StringIO()), self.assertRaises(SystemExit):
                factorial.parse_args(['--prepare','--run_dir','/tmp/unused',*flags])

    def test_full_cpu_pipeline_and_resume_after_forced_turn(self):
        outcomes = []
        for split in (False, True):
            with tempfile.TemporaryDirectory() as temp:
                root = Path(temp)/'run'; args = self.prepare(root)
                real_turn = factorial.timed_turn; calls = []
                def interrupt_after_five(*a, **kw):
                    calls.append(1)
                    if len(calls) == 6:
                        ep = a[3]
                        ep.game.terminal_state = 'menu'
                        ep.terminal_decision_consumed = False
                        ep.history.append(dict(action='CPU interrupted fixture', feedback='discard'))
                        random.random(); torch.rand(1)
                        raise factorial.BudgetReached()
                    return real_turn(*a, **kw)
                with self.mock_gpu():
                    if split:
                        with patch.object(factorial, 'timed_turn', side_effect=interrupt_after_five):
                            factorial.run(args)
                        summary = json.loads((root/'summary.json').read_text())
                        self.assertEqual(summary['status'], 'budget_exhausted')
                        self.assertEqual(summary['completed'], 2)
                        self.assertEqual(summary['current_trial_steps'], 1)
                        args.resume = True
                    factorial.run(args)
                result = json.loads((root/'summary.json').read_text())
                self.assertEqual(result['status'], 'completed'); self.assertEqual(result['completed'], 4)
                self.assertEqual(result['ppo_updates'], 0)
                self.assertEqual([x['on_turns'] for x in result['results']], [0,0,1,1])
                self.assertTrue(all(x['steps']==2 and x['ending']=='continuation_cap' for x in result['results']))
                events = []
                for file in sorted(root.glob('events_*.jsonl')):
                    with file.open() as stream:
                        events.extend(json.loads(line) for line in stream if line.strip())
                steps = sorted((x for x in events if x['event']=='step'), key=lambda x:(x['trial_id'],x['branch_turn']))
                outcomes.append((result['results'], [(x['trial_id'],x['branch_turn'],x['prompt_sha256'],x['action']) for x in steps]))
        self.assertEqual(outcomes[0], outcomes[1])


if __name__ == '__main__':
    unittest.main()
