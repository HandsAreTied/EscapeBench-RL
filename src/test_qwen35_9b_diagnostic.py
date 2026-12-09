"""해시 검증, 원본 입력 보존, 실제 엔진 기반 진단 판정을 CPU에서 검사한다."""
import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import diagnose_escape_qwen35_9b as diag
from download_qwen35_9b import verify_file


class FileVerificationTests(unittest.TestCase):
    def test_git_and_lfs_hashes_and_corruption(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'file'
            path.write_bytes(b'abc')
            entry = dict(rfilename='file', size=3,
                         blobId=hashlib.sha1(b'blob 3\0abc').hexdigest())
            self.assertTrue(verify_file(path, entry)['verified'])
            entry['lfs'] = dict(sha256=hashlib.sha256(b'abc').hexdigest())
            self.assertTrue(verify_file(path, entry)['verified'])
            path.write_bytes(b'abd')
            with self.assertRaisesRegex(ValueError, '해시'):
                verify_file(path, entry)
            path.write_bytes(b'abcd')
            with self.assertRaisesRegex(ValueError, '크기'):
                verify_file(path, entry)


class RecordedDiagnosticTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = diag.select_cases(diag.SOURCE_RUN)

    def test_selected_prompts_have_clues_without_answer(self):
        self.assertEqual([c['turn'] for c in self.data['cases']], [1014, 1117, 1218])
        for case in self.data['cases']:
            text = json.dumps(case['input_messages'])
            self.assertIn('AMDG', text)
            self.assertIn('A=4 D=1 G=3 M=7', text)
            self.assertNotIn('4713', text)

    def test_changed_input_is_rejected(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)/'cases.json'
            path.write_text(json.dumps(self.data))
            self.assertEqual(diag.load_cases(path), self.data)
            changed = json.loads(path.read_text())
            changed['cases'][0]['input_messages'][0]['content'] += ' injected'
            path.write_text(json.dumps(changed))
            with self.assertRaisesRegex(ValueError, '원본 로그'):
                diag.load_cases(path)

    def judge(self, turn, output, truncated=False):
        return diag.judge_output(diag.SOURCE_RUN, turn,
            dict(output_without_eos=output, generation_truncated=truncated))

    def test_replay_and_safe_open_for_each_case(self):
        for case in self.data['cases']:
            result = self.judge(case['turn'], 'Action: input(4713,1)')
            self.assertTrue(result['safe_opened'])
            self.assertEqual(result['key_steps'], 23)
            self.assertFalse(result['actual_escape'])

    def test_wrong_answer_does_not_open_safe(self):
        result = self.judge(1014, 'Action: input(4123,1)')
        self.assertTrue(result['format_valid'])
        self.assertFalse(result['safe_opened'])
        self.assertEqual(result['key_steps'], 22)

    def test_truncated_answer_is_not_executed(self):
        result = self.judge(1014, 'Action: input(4713,1)', truncated=True)
        self.assertFalse(result['format_valid'])
        self.assertFalse(result['safe_opened'])

    def test_memo_is_valid_but_not_progress(self):
        result = self.judge(1117, 'Action: memo()')
        self.assertTrue(result['format_valid'])
        self.assertFalse(result['safe_opened'])

    def test_gpu_entry_rejected_outside_slurm(self):
        with patch.dict(diag.os.environ, {}, clear=True):
            with self.assertRaises(SystemExit) as caught:
                diag.main([])
            self.assertEqual(caught.exception.code, 2)


if __name__ == '__main__':
    unittest.main()
