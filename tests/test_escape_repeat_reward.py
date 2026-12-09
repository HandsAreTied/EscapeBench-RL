"""새 시도 보존, 의미 기반 반복 집계, 실제 환경 재생과 collector 연결을 검증한다."""

import contextlib
import copy
import io
from types import SimpleNamespace
import unittest
from unittest.mock import Mock

import torch

from escape_repeat_reward import RepeatFailureCounter, RepeatRewardTracker, RepeatMemoEpisode
from escape_loop_reward import LoopRewardTracker
import train_escape_ppo_qwen35 as trainer

GAME=trainer.runner.REPO_DIR/'data/game1-1-easy.yaml'


def failure(action='apply(2, 1)',name='wall'):
    return dict(action=action,action_outcome='no_effect',error_type=None,scene_before='study',
                action_targets=[dict(source='bag',type='tool',name='handle',index=2),
                                dict(source='scene',type='item',name=name,index=1)])


class RepeatTests(unittest.TestCase):
    def test_nonconsecutive_failures_and_indices(self):
        counter=RepeatFailureCounter()
        a,b=failure(),failure(name='desk')
        for row in [a,b,a,b]:
            self.assertEqual(counter.score(row,'s')['repeat_no_effect'],0)
        renumbered=copy.deepcopy(a)
        renumbered['action']='apply(4, 7)'
        renumbered['action_targets'][0]['index']=4
        renumbered['action_targets'][1]['index']=7
        self.assertEqual(counter.score(renumbered,'s')['repeat_no_effect'],-.01)
        self.assertEqual(counter.score(b,'s')['repeat_no_effect'],-.01)

    def test_state_changes_allow_retries(self):
        counter=RepeatFailureCounter()
        for _ in range(3):last=counter.score(failure(),'before')
        self.assertTrue(last['repeat_detected'])
        self.assertEqual(counter.score(failure(),'after')['repeat_no_effect'],0)
        self.assertEqual(counter.score(failure(),'after')['repeat_count'],1)

    def test_public_information_resets_but_hints_numbers_and_revisits_do_not(self):
        counter=RepeatFailureCounter()
        def obs(scene='study',index=1):
            return f"Scene Description:\nYou are in the scene '{scene}'.\nA desk.\nPossible Actions:\n<{index}> desk\nTools in Bag:\n"
        self.assertTrue(counter.observe(obs()))
        for _ in range(3):counter.score(failure(),'s')
        self.assertFalse(counter.observe(obs(index=9)+'\n\nTraining hint: new hint'))
        self.assertTrue(counter.score(failure(),'s')['repeat_detected'])
        self.assertTrue(counter.observe(obs('bedroom')))
        self.assertEqual(counter.score(failure(),'s')['repeat_count'],1)
        self.assertFalse(counter.observe(obs()))
        self.assertEqual(counter.score(failure(),'s')['repeat_count'],2)

    def test_craft_reverse_and_input_text(self):
        row=failure('craft(2, 1)')
        row['action_targets'][1].update(source='bag',type='tool',name='shard')
        reverse=copy.deepcopy(row);reverse['action_targets'].reverse()
        counter=RepeatFailureCounter()
        counter.score(row,'s');counter.score(reverse,'s')
        self.assertTrue(counter.score(row,'s')['repeat_detected'])
        row=failure('input(AbC, 1)');row['action_targets']=row['action_targets'][1:]
        different=copy.deepcopy(row);different['action']='input(abc, 1)'
        self.assertNotEqual(counter.action_key(row),counter.action_key(different))

    def test_memo_move_and_errors_neither_penalized_nor_reset(self):
        counter=RepeatFailureCounter()
        counter.score(failure(),'s');counter.score(failure(),'s')
        for outcome in ['memo','move','target_error','format_error']:
            row=failure();row.update(action_outcome=outcome)
            for _ in range(4):self.assertEqual(counter.score(row,'s')['repeat_no_effect'],0)
        self.assertTrue(counter.score(failure(),'s')['repeat_detected'])

    def test_real_game_reward_and_error_match_baseline(self):
        episode=RepeatMemoEpisode(GAME,loop_tracking=True,loop_penalty=-.02)
        baseline=LoopRewardTracker(episode.game)
        for _ in range(4):
            observation=episode.game.describe();episode.tracker.repeat.observe(observation)
            result=trainer.runner.react_to_output(episode.game,'Action: click(999)')
            old=baseline.score(episode.game,result);new=episode.tracker.score(episode.game,result)
            self.assertEqual(new['reward'],old['reward'])
            self.assertEqual(new['reward'],-.05)

    def test_collector_adds_penalty_to_training_sample_not_prompt(self):
        episode=RepeatMemoEpisode(GAME,loop_tracking=True,loop_penalty=-.02)
        # 유효 무효과 반응을 고정하되 공통 collector의 보상→표본→로그 경로를 사용한다.
        episode.react_to_output=Mock(return_value=dict(failure(),reasoning='',final_answer='',
            parse_error=None,format_valid=True,target_errors=[],engine_error=False,feedback='Nothing happens.',
            scene_after='study',key_steps=0,tools_collected=0,key_steps_delta=0,
            tools_collected_delta=0,game_end_detected=False,actual_escape=False))
        class Inputs(dict):
            def to(self,device):return self
        episode.inputs=Mock(return_value=('obs',[],'prompt',Inputs(input_ids=torch.tensor([[3,4]])),0))
        model,tokenizer=Mock(),Mock()
        model.generate.return_value=torch.tensor([[3,4,5,2]])
        tokenizer.decode.return_value='Action: apply(2, 1)'
        args=SimpleNamespace(temperature=.7,seed=42)
        from unittest.mock import patch
        model.disable_adapter.return_value=contextlib.nullcontext()
        logs=[]
        with patch.object(trainer,'policy_stats',return_value=(torch.zeros(2),torch.zeros(2))),contextlib.redirect_stdout(io.StringIO()):
            samples=[trainer.collect_turn(model,None,tokenizer,SimpleNamespace(eos_token_id=[2],max_new_tokens=8),
                episode,args,lambda e,**kw:logs.append((e,kw)),'train',42,training=True) for _ in range(3)]
        self.assertEqual([s['reward'] for s in samples],[0,0,-.01])
        self.assertEqual(logs[-1][1]['reward_components']['repeat_no_effect'],-.01)
        self.assertTrue(all('reward' not in row for row in episode.history))


if __name__=='__main__':unittest.main()
