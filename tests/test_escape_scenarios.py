import collections
import contextlib
import copy
import io
import json
import unittest
from unittest.mock import patch
import torch
from torch import nn
import play_escape_qwen35_9b_scenarios as entry


class ScenarioTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer=entry.AutoTokenizer.from_pretrained(entry.goal.verified_snapshot(),local_files_only=True)

    def test_context_restores_aliases_after_error(self):
        original=entry.runner.actual_escape
        with self.assertRaises(RuntimeError):
            with entry.scenario_context('game2-1-easy'):
                self.assertIsNot(original,entry.runner.actual_escape)
                raise RuntimeError('test cleanup')
        self.assertIs(original,entry.runner.actual_escape)
        self.assertIs(entry.trainer.TrainingHints,entry.TrainingHints)

    def test_three_reference_paths_reach_real_terminal(self):
        for game in entry.SCENARIOS:
            with self.subTest(game=game),entry.scenario_context(game) as escaped,contextlib.redirect_stdout(io.StringIO()):
                entry.runner.global_vars.reset_global_vars()
                graph=entry.runner.Graph(str(entry.paths(game)[0]),use_index=False)
                self.assertFalse(escaped(graph))
                refs=entry.TrainingHints(entry.paths(game)[1]).reference
                for row in refs:
                    target=row['position'].split(' -> ')[-1]
                    queue=collections.deque([(graph.current_scene,[])]);seen={graph.current_scene};route=None
                    while queue:
                        current,chain=queue.popleft()
                        if current==target:route=chain;break
                        for dest in graph.scenes[current].scene_relations.values():
                            if dest not in seen and graph.scenes[dest].visible:
                                seen.add(dest);queue.append((dest,chain+[dest]))
                    self.assertIsNotNone(route)
                    for dest in route:
                        label=next(k for k,v in graph.scenes[graph.current_scene].scene_relations.items() if v==dest)
                        graph.describe();feedback=graph.react(f'move({label})')
                        self.assertNotIn('Error raised',feedback)
                    graph.describe();feedback=graph.react(row['action_answer'])
                    self.assertNotIn('Error raised',feedback)
                self.assertTrue(escaped(graph))
                self.assertIn('game end',feedback.lower())
                self.assertEqual(entry.runner.global_vars.count.key_steps,entry.SCENARIOS[game][3])

    def test_real_inputs_and_hint_on_collector_without_training(self):
        original_to=torch.Tensor.to
        def cpu_to(tensor,*args,**kwargs):
            if args and str(args[0])=='cuda':args=('cpu',*args[1:])
            if str(kwargs.get('device'))=='cuda':kwargs['device']='cpu'
            return original_to(tensor,*args,**kwargs)
        for game in entry.SCENARIOS:
            with self.subTest(game=game):
                cfg=entry.settings(52,1601)
                checks=entry.check_inputs(self.tokenizer,game,cfg)
                self.assertFalse(checks['off']['thinking']);self.assertTrue(checks['on']['thinking'])
                model=nn.Linear(2,2);model.requires_grad_(False);model.eval()
                before=copy.deepcopy(model.state_dict());events=[];caps=[]
                def generate(**kw):
                    cap=kw['generation_config'].max_new_tokens;caps.append(cap)
                    text='Review clue.</think>Action: memo()' if cap==4192 else 'invalid'
                    ids=self.tokenizer.encode(text,add_special_tokens=False)+[self.tokenizer.eos_token_id]
                    return torch.cat([kw['input_ids'],torch.tensor([ids])],dim=1)
                model.generate=generate
                generation=entry.runner.GenerationConfig(max_new_tokens=4192,eos_token_id=[self.tokenizer.eos_token_id])
                with patch.object(torch.Tensor,'to',cpu_to),contextlib.redirect_stdout(io.StringIO()), \
                     patch.object(entry.trainer,'update_policy',side_effect=AssertionError('PPO forbidden')), \
                     patch.object(entry.trainer,'attach_lora',side_effect=AssertionError('LoRA forbidden')), \
                     patch.object(entry.trainer,'policy_stats',side_effect=AssertionError('Critic forbidden')):
                    result=entry.evaluate(model,self.tokenizer,generation,cfg,game,
                        lambda event,**fields:events.append(dict(event=event,**fields)))
                self.assertEqual(result[0]['turns'],52)
                self.assertEqual(caps.count(4192),1)
                self.assertFalse(result[0]['actual_escape'])
                hints=[x for x in events if x['event']=='hint']
                self.assertEqual(len(hints),1)
                self.assertIn(entry.TrainingHints(entry.paths(game)[1]).reference[0]['position'],hints[0]['text'])
                for name,value in model.state_dict().items():torch.testing.assert_close(value,before[name])


if __name__=='__main__':unittest.main()
