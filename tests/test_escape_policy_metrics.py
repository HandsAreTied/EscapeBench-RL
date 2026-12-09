"""지표 경계 처리를 검증한다. 실제 모델/환경 실행은 하지 않는다."""
import sys
import unittest
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))
from analyze_escape_policy_metrics import analyze_branch


def fixture():
    rows = []
    # 행동1: 도구, 행동3: 첫 힌트와 동시 진척, 행동4~5: 진척 없는 종료 꼬리.
    for t, key, tool, dk, dt, hint in [(0,0,1,0,1,False), (1,0,1,0,0,False),
                                      (2,1,2,1,1,True), (3,1,2,0,0,True), (4,1,2,0,0,False)]:
        rows.append(dict(game='g', seed=1, turn=t, key_steps=key, tools_collected=tool,
                         key_steps_delta=dk, tools_collected_delta=dt, hint={} if not hint else {'text':'hint'},
                         adaptive_reasoning={'new_hint_exposure':t==2}, actual_escape=False,
                         action_outcome='progress' if dk or dt else 'no_effect'))
    final = dict(game='g', seed=1, start_turn=0, turns=5, planned_turns=5, key_steps=1,
                 total_key_steps=2, actual_escape=False, status='turn_limit',
                 episode=dict(turns=5,key_steps=1,tools_collected=2,actual_escape=False,hint_count=1,
                              outcomes=dict(Counter(r['action_outcome'] for r in rows))))
    return rows, final


class MetricsTests(unittest.TestCase):
    def test_hint_before_action_and_shared_gap(self):
        rows, final = fixture()
        result = analyze_branch(rows, final, (2,2), 'test')
        self.assertEqual(result['early_exit_progress_pct'], 25)
        self.assertEqual(result['first_hint_action'], 3)
        self.assertEqual(result['hints_used'], 1)
        self.assertEqual([(i['kind'],i['actions']) for i in result['intervals']], [('tool',1),('tool',2),('key',2)])
        self.assertEqual(result['trailing_no_progress_actions'], 2)
        self.assertTrue(result['tail_censored'])
        self.assertIsNone(result['escape_steps'])

    def test_no_hint_escape_uses_final_progress(self):
        rows, final = fixture()
        for r in rows:
            r['hint'] = None
            r['adaptive_reasoning']['new_hint_exposure'] = False
        rows[-1]['actual_escape'] = final['actual_escape'] = final['episode']['actual_escape'] = True
        final['status'] = 'escaped'
        final['episode']['hint_count'] = 0
        result = analyze_branch(rows, final, (2,2), 'test')
        self.assertEqual(result['early_exit_progress_pct'], 75)
        self.assertEqual(result['early_exit_endpoint'], 'episode_end_without_hint')
        self.assertEqual(result['escape_steps'], 5)
        self.assertFalse(result['tail_censored'])

    def test_missing_action_rejected(self):
        rows, final = fixture()
        del rows[1]
        with self.assertRaisesRegex(ValueError, '누락/중복'):
            analyze_branch(rows, final, (2,2), 'test')

    def test_counter_decrease_rejected(self):
        rows, final = fixture()
        rows[3]['key_steps'] = 0
        with self.assertRaisesRegex(ValueError, '진척 감소'):
            analyze_branch(rows, final, (2,2), 'test')

    def test_summary_mismatch_rejected(self):
        rows, final = fixture()
        final['episode']['hint_count'] = 2
        with self.assertRaisesRegex(ValueError, '힌트 수'):
            analyze_branch(rows, final, (2,2), 'test')

    def test_multiple_keys_not_multiple_events(self):
        rows, final = fixture()
        for r in rows[2:]:
            r['key_steps'] = 2
        rows[2]['key_steps_delta'] = 2
        final['key_steps'] = final['episode']['key_steps'] = 2
        result = analyze_branch(rows, final, (2,2), 'test')
        self.assertEqual(len(result['intervals']), 3)
        self.assertEqual(result['intervals'][-1]['delta'], 2)


if __name__ == '__main__':
    unittest.main()
