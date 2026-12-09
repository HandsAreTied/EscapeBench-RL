"""실제 공개 관찰의 도구 번호와 교정 이력의 연속성을 검증한다."""
import copy
import unittest
import build_escape_corrections as corrections


class CorrectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tokenizer=corrections.runtime.base.AutoTokenizer.from_pretrained(
            corrections.runtime.base.goal.verified_snapshot(),local_files_only=True)

    def test_collect_then_craft_uses_corrected_history_and_current_indices(self):
        d=corrections.expert.Demonstration('game1-1-easy','B',self.tokenizer)
        d.move('K','RC');d.click('battery');d.move('K','ST')
        branch=copy.deepcopy(d.branch);p=branch.prepare(self.tokenizer,d.cfg)
        original=dict(branch_id='unit',turn=branch.episode.turn,game=d.game,action='apply(1, 1)',
                      action_outcome='target_error',policy_version=0)
        candidates=list(corrections.candidates(p['observation'],{'flashlight'}))
        self.assertEqual(candidates[0][:2],('click',('flashlight',)))
        row=corrections.corrected_row(branch,p,self.tokenizer,original,*candidates[0],'collect')
        self.assertGreater(row['event']['tools_collected_delta'],0)
        p2=branch.prepare(self.tokenizer,d.cfg)
        self.assertIn(row['event']['feedback'],p2['messages'][0]['content'])
        craft=next(c for c in corrections.candidates(p2['observation'],set()) if c[0]=='craft')
        row2=corrections.corrected_row(branch,p2,self.tokenizer,original,*craft,'craft')
        self.assertGreater(row2['event']['key_steps_delta'],0)
        self.assertIn('craft(2, 1)',row2['assistant_target'])
        self.assertEqual(d.branch.prepare(self.tokenizer,d.cfg)['messages'],p['messages'])

    def test_crafting_requires_both_public_bag_tools(self):
        d=corrections.expert.Demonstration('game1-1-easy','A',self.tokenizer)
        p=d.prepare()
        self.assertFalse(any(v=='craft' for v,_,_ in corrections.candidates(p['observation'],set())))


if __name__=='__main__':unittest.main()
