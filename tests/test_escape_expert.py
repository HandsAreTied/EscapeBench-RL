"""Expert 데이터의 관찰 근거·Train 경계·출력/학습 마스크 오염 방지를 검증한다."""
import copy
from contextlib import redirect_stdout
import io
import unittest

import torch
import build_escape_expert as expert


class ExpertTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.tokenizer = expert.runtime.base.AutoTokenizer.from_pretrained(
            expert.runtime.base.goal.verified_snapshot(), local_files_only=True)

    def demo(self):
        return expert.Demonstration('game1-1-easy','A',self.tokenizer)

    def test_test_environment_is_rejected(self):
        with self.assertRaisesRegex(ValueError,'Train'):
            expert.Demonstration('game3-2-easy','A',self.tokenizer)

    def test_public_resolution_separates_tools_scenes_and_items(self):
        d=self.demo();p=d.prepare()
        items,moves,bag=expert.public_tables(p['observation'])
        self.assertTrue(items);self.assertTrue(moves);self.assertFalse(bag)
        passage=next(iter(moves))
        self.assertEqual(expert.resolve(p['observation'],'move',(passage,)),f'move({moves[passage]})')
        with self.assertRaises(KeyError):expert.resolve(p['observation'],'click',(passage,))
        with self.assertRaises(KeyError):expert.resolve(p['observation'],'apply',('imaginary key',next(iter(items))))

    def test_unobserved_memory_and_hidden_code_are_rejected_before_action(self):
        d=self.demo()
        with self.assertRaisesRegex(ValueError,'unobserved'):
            d.need_memory('invalid',('SECRET_UNSEEN',),'Read earlier observations.')
        with self.assertRaisesRegex(ValueError,'Exit code absent'):
            d.code('exit','right door to the exit')
        self.assertEqual(d.branch.episode.turn,0)
        self.assertEqual(d.rows,[])

    def test_missing_evidence_does_not_execute(self):
        d=self.demo()
        with self.assertRaisesRegex(ValueError,'Missing evidence'):
            d.emit('click','telephone cabinet',evidence=('UNSEEN_FACT',))
        self.assertEqual(d.branch.episode.turn,0)

    def test_visible_evidence_skips_memory(self):
        d=self.demo()
        d.need_memory('already_visible',('telephone cabinet',),'Read earlier observations.')
        self.assertEqual(d.gates[-1]['queries'],0)
        self.assertEqual(d.branch.episode.turn,0)

    def test_replay_rejects_changed_prompt_evidence_and_labels(self):
        d=self.demo();d.move('K')
        for change in ('prompt','evidence','labels'):
            rows=copy.deepcopy(d.rows)
            if change=='prompt':rows[0]['input_messages'][0]['content']+=' Secret answer.'
            elif change=='evidence':rows[0]['evidence'][0]['quote']='FORGED'
            else:rows[0]['labels'][0]=123
            with self.subTest(change=change), self.assertRaises(AssertionError):
                expert.validate_replay(rows,self.tokenizer)

    def test_on_turn_not_filled_with_invented_reasoning(self):
        d=self.demo()
        d.branch.episode.hints.active=dict(reference_index=0,text='Training hint: fixture.',kind='fixture')
        d.branch.episode.hints.remaining=d.branch.episode.hints.window_turns
        with self.assertRaisesRegex(ValueError,'Natural ON'):
            d.emit('click','telephone cabinet')
        self.assertEqual(d.branch.episode.turn,0)


if __name__=='__main__':unittest.main()
