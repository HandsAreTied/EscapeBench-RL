"""실제 세 환경 복원, RNG 연속성, 저장 경계와 손상/조건 변경 거부."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import torch
import escape_batch_resume as r
import play_escape_qwen35_9b_batch_resume as app


class ResumeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(2)
        cls.cfg=r.entry.base.settings(64,0)
        cls.tokenizer=r.entry.base.AutoTokenizer.from_pretrained(r.entry.base.goal.verified_snapshot(),local_files_only=True)

    def setUp(self):
        self.tmp=tempfile.TemporaryDirectory();self.addCleanup(self.tmp.cleanup)
        self.root=Path(self.tmp.name)
        self.silence=contextlib.redirect_stdout(io.StringIO());self.silence.__enter__()
        self.addCleanup(self.silence.__exit__,None,None,None)

    def branches(self):
        return r.entry.make_branches(r.entry.GAMES,[1601],self.cfg)

    def manifest(self):
        return dict(model=r.entry.base.goal.MODEL_ID,revision=r.entry.base.goal.REVISION,
                    source_sha256={},adapter_loaded=False,training_updates=0,settings=vars(self.cfg),
                    games=list(r.entry.GAMES),seeds=[1601],turns=64,max_batch=12,memory_target=.82)

    def play(self,b,action='memo()',bad=False):
        p=b.prepare(self.tokenizer,self.cfg)
        output=('Review clues.</think>\n' if p['selected'].thinking else '')+'Plan: Inspect observed clues.\nAction: '+action
        if bad:output='invalid format'
        decoded=dict(raw_output=output,output_without_eos=output,stopped_on_eos=True,stop_token_id=1,generation_truncated=False)
        return b.commit(p,decoded,[1],0.,lambda *a,**kw:None)

    def test_checkpoint_preserves_hints_memo_plan_history_and_next_action_all_games(self):
        branches=self.branches()
        for b in branches:
            self.play(b,'click(1)')
            for _ in range(50):self.play(b)
            self.play(b,bad=True)
            b.generator=torch.Generator().manual_seed(b.generator_seed)
            torch.rand(7,generator=b.generator)
        before={b.id:r.branch_fingerprint(b,self.tokenizer,self.cfg) for b in branches}
        path=r.save_checkpoint(self.root,branches,self.manifest(),{'kind':'test'})
        loaded=r.load_checkpoint(path)
        after=r.attach_generators(loaded,device='cpu')
        for original,restored in zip(branches,after):
            self.assertEqual(r.branch_fingerprint(restored,self.tokenizer,self.cfg),before[original.id])
            self.assertEqual(self.play(original),self.play(restored))
            self.assertTrue(torch.equal(torch.rand(8,generator=original.generator),torch.rand(8,generator=restored.generator)))

    def test_log_replay_checks_every_input_and_result_and_ignores_partial_tail(self):
        branches=self.branches();run=self.root/'run';run.mkdir()
        (run/'manifest.json').write_text(json.dumps(self.manifest()))
        rows=[]
        for _ in range(3):
            for b in branches:rows.append(dict(event='step',**self.play(b)))
        text=''.join(json.dumps(row)+'\n' for row in rows)
        (run/'events.jsonl').write_text(text+'{"event":')
        restored,_,origin=r.replay(run,self.tokenizer)
        self.assertEqual(origin['steps_verified'],9)
        self.assertEqual(origin['events_prefix_bytes'],len(text.encode()))
        for a,b in zip(branches,restored):self.assertEqual(self.play(a),self.play(b))
        rows[2]['feedback']='tampered'
        (run/'events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        with self.assertRaisesRegex(ValueError,'재생 결과 불일치'):r.replay(run,self.tokenizer)
        rows[2]['turn']=4
        (run/'events.jsonl').write_text(''.join(json.dumps(row)+'\n' for row in rows))
        with self.assertRaisesRegex(ValueError,'턴 누락'):r.replay(run,self.tokenizer)

    def test_rng_missing_requires_explicit_seed_and_saved_rng_is_not_overridden(self):
        path=r.save_checkpoint(self.root,self.branches(),self.manifest(),{})
        data=r.load_checkpoint(path)
        with self.assertRaisesRegex(ValueError,'continuation_seed'):r.attach_generators(data,device='cpu')
        a=r.attach_generators(data,device='cpu',continuation_seed=42)
        b=r.attach_generators(r.load_checkpoint(path),device='cpu',continuation_seed=42)
        for x,y in zip(a,b):self.assertTrue(torch.equal(torch.rand(3,generator=x.generator),torch.rand(3,generator=y.generator)))
        saved=r.save_checkpoint(self.root,a,self.manifest(),{})
        data=r.load_checkpoint(saved)
        with self.assertRaisesRegex(ValueError,'덮어쓸'):r.attach_generators(data,device='cpu',continuation_seed=42)
        for item in data['branches']:item['rng_device']='cuda:0'
        with self.assertRaisesRegex(ValueError,'종류'):r.attach_generators(data,device='cpu')

    def test_cpu_check_roundtrip_keeps_opaque_rng_records(self):
        branches=self.branches()
        for b in branches:b.generator=torch.Generator().manual_seed(42)
        data=r.load_checkpoint(r.save_checkpoint(self.root,branches,self.manifest(),{}))
        records={i['branch'].id:i for i in data['branches']}
        saved=r.save_checkpoint(self.root,[i['branch'] for i in data['branches']],self.manifest(),{},rng_records=records)
        again=r.load_checkpoint(saved)
        for x,y in zip(data['branches'],again['branches']):
            self.assertTrue(torch.equal(x['rng'],y['rng']))
            self.assertEqual(x['rng_device'],y['rng_device'])

    def test_corrupt_checkpoint_source_changes_and_config_changes_are_rejected(self):
        path=r.save_checkpoint(self.root,self.branches(),self.manifest(),{})
        with (path/'state.pkl').open('ab') as stream:stream.write(b'corrupt')
        with self.assertRaisesRegex(ValueError,'무결성'):r.load_checkpoint(path)
        manifest=self.manifest();manifest['source_sha256']={'src/escape_batch_resume.py':'bad'}
        with self.assertRaisesRegex(ValueError,'소스 불일치'):r.verify_sources(manifest)
        args=app.arguments(['--turns','128','--check'])
        with self.assertRaisesRegex(ValueError,'조건 변경'):app.protocol_args(args,self.manifest())

    def test_atomic_publish_failure_keeps_previous_latest(self):
        old=r.save_checkpoint(self.root,self.branches(),self.manifest(),{})
        original=r.os.replace
        def fail(src,dest):
            if Path(dest).name=='LATEST':raise OSError('simulated failure')
            return original(src,dest)
        with patch.object(r.os,'replace',side_effect=fail):
            with self.assertRaises(OSError):r.save_checkpoint(self.root,self.branches(),self.manifest(),{})
        self.assertEqual(r.load_checkpoint(self.root)['path'],str(old))

    def loop(self,root,branches,fail_call=None,commit_failure=False):
        root.mkdir(exist_ok=True)
        args=SimpleNamespace(turns=12,games=list(r.entry.GAMES),checkpoint_turns=3,checkpoint_seconds=300)
        calls=0;events=[]
        def generate(model,tokenizer,generation,prepared,deadline):
            nonlocal calls
            calls+=1
            for p in prepared:torch.rand(1,generator=p['branch'].generator)
            if calls==fail_call:raise r.entry.batch.GenerationDeadline('test deadline')
            responses=[]
            for p in prepared:
                output='Plan: Inspect observed clues.\nAction: memo()'
                responses.append((dict(raw_output=output,output_without_eos=output,stopped_on_eos=True,stop_token_id=1,generation_truncated=False),[1]))
            return responses
        with contextlib.ExitStack() as stack:
            stack.enter_context(patch.object(r.entry,'try_generate',side_effect=generate))
            stack.enter_context(patch.object(torch.cuda,'reset_peak_memory_stats'))
            stack.enter_context(patch.object(r.entry,'memory_stats',return_value=dict(device_used_bytes=10,reserved_bytes=10,peak_allocated_bytes=10,total_bytes=100)))
            stack.enter_context(patch.object(r.entry,'utilization',return_value={}))
            if commit_failure:stack.enter_context(patch.object(branches[1],'commit',side_effect=RuntimeError('commit failure')))
            report=app.run_loop(None,self.tokenizer,None,branches,self.cfg,args,root,self.manifest(),{},
                lambda event,**fields:events.append(dict(event=event,**fields)),time.monotonic()+100,time.monotonic()+100,r.entry.BatchSizing())
        return report,events

    def test_interrupted_generation_resume_matches_uninterrupted_cpu_rng_and_state(self):
        a=self.branches();b=self.branches()
        for branch in a+b:branch.generator=torch.Generator().manual_seed(branch.generator_seed)
        complete,_=self.loop(self.root/'whole',a)
        first,_=self.loop(self.root/'first',b,fail_call=4)
        self.assertEqual(first['reason'],'generation_time_limit')
        loaded=r.load_checkpoint(self.root/'first/checkpoints')
        continued=r.attach_generators(loaded,device='cpu')
        final,_=self.loop(self.root/'last',continued)
        self.assertEqual(final['reason'],'completed')
        for x,y in zip(a,continued):
            self.assertEqual(r.branch_fingerprint(x,self.tokenizer,self.cfg),r.branch_fingerprint(y,self.tokenizer,self.cfg))
            self.assertTrue(torch.equal(x.generator.get_state(),y.generator.get_state()))
        self.assertLess(final['session_environment_turns'],final['total_environment_turns'])

    def test_completed_reference_games_stay_terminal_after_restore(self):
        from test_escape_batch_scenarios import BatchScenarioTests
        fixture=BatchScenarioTests('test_three_reference_solutions_through_indexed_plan_action_commit')
        fixture.cfg=self.cfg;fixture.tokenizer=self.tokenizer
        original=fixture.play;completed=[]
        def capture(branch,*args,**kwargs):
            event=original(branch,*args,**kwargs)
            if event['actual_escape']:
                path=r.save_checkpoint(self.root,[branch],self.manifest(),{})
                restored=r.load_checkpoint(path)['branches'][0]['branch']
                self.assertTrue(restored.finished(2048))
                self.assertEqual(restored.result(2048,'completed')['status'],'escaped')
                self.assertEqual(r.branch_fingerprint(branch,self.tokenizer,self.cfg),r.branch_fingerprint(restored,self.tokenizer,self.cfg))
                completed.append(branch.game_name)
            return event
        fixture.play=capture
        fixture.test_three_reference_solutions_through_indexed_plan_action_commit()
        self.assertEqual(set(completed),set(r.entry.GAMES))

    def test_commit_error_does_not_publish_partial_batch(self):
        branches=self.branches()
        for b in branches:b.generator=torch.Generator().manual_seed(b.generator_seed)
        # 저장 대상 객체 자체를 mock으로 바꾸면 pickle 대상도 오염되므로 클래스 메서드를 패치한다.
        original=r.entry.ScenarioBranch.commit;count=0
        def fail_second(branch,*args,**kwargs):
            nonlocal count
            count+=1
            if count==2:raise RuntimeError('commit failure')
            return original(branch,*args,**kwargs)
        with patch.object(r.entry.ScenarioBranch,'commit',new=fail_second):
            with self.assertRaisesRegex(RuntimeError,'commit failure'):self.loop(self.root/'partial',branches)
        loaded=r.load_checkpoint(self.root/'partial/checkpoints')
        self.assertTrue(all(i['branch'].episode.turn==0 for i in loaded['branches']))


if __name__=='__main__':unittest.main()
