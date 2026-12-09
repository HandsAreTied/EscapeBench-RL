"""공개 관찰 메모의 누출 방지·조회 턴/보상·실제 입력 연결을 CPU에서 검증한다."""

import contextlib
import io
import json
from pathlib import Path
from types import SimpleNamespace
import unittest
from unittest.mock import Mock, patch

import torch
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

import escape_observation_memo as memo
import train_escape_ppo_qwen35 as trainer
from escape_loop_reward import world_signature


class MemoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        path = snapshot_download(memo.runner.MODEL_ID, revision=memo.runner.REVISION,
                                 cache_dir=memo.runner.CACHE_DIR, local_files_only=True)
        cls.tokenizer = AutoTokenizer.from_pretrained(path, local_files_only=True)
        cls.game_path = memo.runner.REPO_DIR / 'data/game1-1-easy.yaml'
        cls.args = SimpleNamespace(memory=10, context_limit=4096, max_new_tokens=256)

    def observation(self, text, scene='test'):
        return (f"Scene Description:\nYou are in the scene '{scene}'.\n{text}\n\n"
                'Possible Actions:\n<999> UNRECORDED_ACTION\n\nTools in Bag:\n'
                '<4> example tool: visible tool description\n\nTraining hint: UNRECORDED_HINT')

    def test_only_public_text_and_deduplication(self):
        book = memo.ObservationMemo()
        book.observe(self.observation('OBSERVED_CLUE'), 1)
        book.observe(self.observation('OBSERVED_CLUE'), 2)
        self.assertEqual(len(book.records), 2)
        self.assertEqual(book.records[('scene', 'test')]['turn'], 1)
        text, _, _ = book.read(self.tokenizer)
        self.assertIn('OBSERVED_CLUE', text)
        self.assertNotIn('UNRECORDED', text)
        self.assertNotIn('<4>', text)
        book.observe(self.observation('UPDATED_CLUE'), 3)
        text, _, _ = book.read(self.tokenizer)
        self.assertIn('UPDATED_CLUE', text)
        self.assertNotIn('OBSERVED_CLUE', text)

    def test_full_paging_keeps_all_records(self):
        book = memo.ObservationMemo()
        for i in range(30):
            book.observe(self.observation(f'MARKER_{i}_END ' + 'observed description ' * 90,
                                          scene=f'scene_{i}'), i)
        first, page, pages = book.read(self.tokenizer)
        self.assertGreater(pages, 1)
        texts = [first] + [book.read(self.tokenizer)[0] for _ in range(pages - 1)]
        for i in range(30):
            self.assertIn(f'MARKER_{i}_END', '\n'.join(texts))
        for text in texts:
            self.assertLessEqual(len(self.tokenizer.encode(text, add_special_tokens=False)), memo.PAGE_TOKENS)
        self.assertEqual(book.read(self.tokenizer)[1], 1)

    def test_recorded_clues_survive_long_history_and_are_query_only(self):
        episode = memo.MemoEpisode(self.game_path)
        episode.memo.observe(self.observation('AMDG', 'desk'), 558)
        episode.memo.observe(self.observation('A=4 D=1 G=3 M=7', 'wall'), 574)
        episode.turn = 796
        episode.history = [dict(position='test', action='move(1)', feedback='Moved.') for _ in range(40)]
        _, messages, _, _, _ = episode.inputs(self.tokenizer, self.args)
        self.assertNotIn('AMDG', messages[0]['content'])
        result = episode.react_to_output(episode.game, 'Action: memo()')
        self.assertIn('AMDG', result['feedback'])
        self.assertIn('A=4 D=1 G=3 M=7', result['feedback'])
        episode.history.append(dict(position=episode.game.current_scene, action='memo()',
                                    parse_error=None, feedback=result['feedback']))
        observation, messages, _, inputs, _ = episode.inputs(self.tokenizer, self.args)
        self.assertIn('AMDG', messages[0]['content'])
        self.assertIn('Current observation:\n' + observation, messages[0]['content'])
        self.assertLessEqual(inputs['input_ids'].shape[1] + 256, 4096)

    def test_memo_collector_consumes_one_turn_zero_reward_and_hint_clock(self):
        episode = memo.MemoEpisode(self.game_path, hint_stuck_turns=1, hint_window_turns=1,
                                   eval_hints=True, loop_tracking=True, loop_penalty=-.02)
        before = world_signature(episode.game)
        original_inputs = episode.inputs
        class CPUInputs(dict):
            def to(self, device):
                return self
        def inputs(*args):
            obs, msgs, prompt, batch, dropped = original_inputs(*args)
            return obs, msgs, prompt, CPUInputs(batch), dropped
        response = self.tokenizer.encode('Action: memo()', add_special_tokens=False) + [248046]
        model = Mock()
        model.generate.side_effect = lambda **kw: torch.cat([
            kw['input_ids'], torch.tensor([response])], dim=1)
        generation = SimpleNamespace(eos_token_id=[248046], max_new_tokens=256)
        events = []
        def log(event, **fields):
            events.append(dict(event=event, **fields))
        with patch.object(episode, 'inputs', side_effect=inputs), \
             patch.object(episode.game, 'react', side_effect=AssertionError('메모가 환경을 실행함')), \
             contextlib.redirect_stdout(io.StringIO()):
            for _ in range(3):
                trainer.collect_turn(model, None, self.tokenizer, generation, episode,
                                     self.args, log, 'goal', 202)
        self.assertEqual(world_signature(episode.game), before)
        self.assertEqual(episode.turn, 3)
        self.assertEqual(episode.summary()['memo_queries'], 3)
        self.assertEqual(episode.summary()['game_action_turns'], 0)
        self.assertEqual(episode.total_reward, 0)
        self.assertEqual(episode.hints.stalled, 3)
        self.assertEqual(episode.tracker.turn, 3)
        self.assertEqual(len([x for x in events if x['event']=='step']), 3)
        self.assertIn('Recorded observations', episode.history[-1]['feedback'])

    def test_malformed_or_truncated_memo_is_not_executed(self):
        episode = memo.MemoEpisode(self.game_path)
        episode.inputs(self.tokenizer, self.args)
        for output, truncated in [('Action: memo()\nmove(1)', False), ('memo(1)', False),
                                   ('Action: memo()', True), ('Action:\nmemo()', False)]:
            result = episode.react_to_output(episode.game, output, truncated=truncated)
            self.assertEqual(result['error_type'], 'format_error')
        self.assertEqual(episode.react_to_output(episode.game, 'ACTION: MeMo()')['action'], 'memo()')

    def test_normal_action_matches_unwrapped_environment(self):
        snapshots = []
        for cls in (trainer.Episode, memo.MemoEpisode):
            episode = cls(self.game_path, loop_tracking=True, loop_penalty=-.02)
            episode.inputs(self.tokenizer, self.args)
            react = getattr(episode, 'react_to_output', memo.runner.react_to_output)
            with contextlib.redirect_stdout(io.StringIO()):
                result = react(episode.game, 'Action: click(1)')
            scored = episode.tracker.score(episode.game, result)
            snapshots.append((result, scored, world_signature(episode.game)))
        self.assertEqual(snapshots[0], snapshots[1])

    def test_original_prompt_plus_only_memo_and_real_log_retention(self):
        root = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_escape_goal/20261124_130135_a324c127')
        base = json.loads((root/'manifest.json').read_text())['instruction']
        self.assertEqual(memo.memo_instruction().replace(memo.MEMO_COMMAND, ''), base)
        book = memo.ObservationMemo()
        with (root/'events.jsonl').open() as stream:
            for line in stream:
                event = json.loads(line)
                if event['event'] == 'step':
                    book.observe(event['observation'], event['turn'])
        text, _, pages = book.read(self.tokenizer)
        text += '\n'.join(book.read(self.tokenizer)[0] for _ in range(pages - 1))
        self.assertIn('AMDG', text)
        self.assertIn('A=4 D=1 G=3 M=7', text)
        # 아직 보지 못한 금고 내부의 출구 암호는 메모에 없어야 한다.
        self.assertNotIn('655324223', text)


if __name__ == '__main__':
    unittest.main()
