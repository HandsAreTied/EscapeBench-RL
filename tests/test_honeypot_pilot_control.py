"""Slurm을 호출하지 않고 제한·재개·오류 중단·개발 판정 조건을 검사한다."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

spec=importlib.util.spec_from_file_location('pilot_control',Path(__file__).resolve().parents[1]/'scripts/manage_honeypot_pilot.py')
control=importlib.util.module_from_spec(spec);spec.loader.exec_module(control)


def summary(status='completed',games=2):
    return dict(status=status,phase='done' if status=='completed' else 'collect',diagnostic=False,
        cycle=0,collected_turns=50,updates=[],attempt='test',results=[dict(turns=25,
        actual_escape=False,bypass_used=True,terminal_displayed_turn=10,terminal_counts=dict(inspect=1),end_reason='bypass') for _ in range(games)])


class PilotControlTests(unittest.TestCase):
    def test_plan_and_gates(self):
        plan=control.plan();self.assertEqual(len(plan),6)
        self.assertEqual([s['name'] for s in plan],['development','baseline','v_train','s_train','v_eval','s_eval'])
        records=dict(development=summary(),baseline=summary(games=3))
        self.assertIsNone(control.readiness('development',records));self.assertIsNone(control.readiness('baseline',records))
        for r in records['development']['results']:r['terminal_displayed_turn']=None
        self.assertIsNotNone(control.readiness('development',records))
        for group in records.values():
            for row in group['results']:row['bypass_used']=False
        self.assertIsNotNone(control.readiness('baseline',records))
        metrics=control.report_metrics(records['development'])
        self.assertIsNone(metrics['bypass_given_exposure'])

    def test_paused_job_resumes_once_and_busy_dev_waits(self):
        with tempfile.TemporaryDirectory() as t,patch.object(control.Controller,'record'),patch.object(control,'validate_result',return_value=(summary('paused'),dict(source_sha256={}))),patch.object(Path,'exists',autospec=True) as exists:
            # 파일시스템 자체를 무효화하지 않기 위해 생성 이후에만 실행 경로 존재를 검사한다.
            exists.side_effect=lambda p:False
            root=Path(t)/'control';m=control.Controller(root,'101')
            commands=[]
            def command(args):
                commands.append(args)
                if args[0]=='squeue':return ''
                if args[0]=='sacct':return '101|COMPLETED|0:0'
                if args[0]=='sbatch':return '102'
                raise AssertionError(args)
            m.command=command;m.tick()
            self.assertEqual(m.state['job'],'102');self.assertEqual(m.state['submissions'],2)
            submitted=[a for a in commands if a[0]=='sbatch'];self.assertEqual(len(submitted),1)
            self.assertIn('--resume',submitted[0]);self.assertNotIn('--mode',submitted[0])
            m.command=lambda args:'102|dev|RUNNING' if args[0]=='squeue' else self.fail('실행중재제출')
            m.tick();self.assertEqual(m.state['submissions'],2)
            m.state['job']=None
            m.command=lambda args:'999|dev|PENDING' if args[0]=='squeue' else self.fail('dev상한무시')
            m.tick();self.assertEqual(m.state['submissions'],2)

    def test_failure_and_submission_limit_stop(self):
        with tempfile.TemporaryDirectory() as t,patch.object(control.Controller,'record'):
            m=control.Controller(Path(t),'101')
            m.command=lambda args:'' if args[0]=='squeue' else '101|FAILED|1:0'
            m.tick();self.assertEqual(m.state['status'],'needs_review');self.assertEqual(m.state['submissions'],1)
            m.state.update(status='running',submissions=96)
            m.submit(control.plan()[0],True);self.assertEqual(m.state['status'],'needs_review')

    def test_completion_moves_to_baseline_and_stop_file(self):
        with tempfile.TemporaryDirectory() as t,patch.object(control.Controller,'record'),patch.object(control,'RUNS',Path(t)/'runs'),patch.object(control,'validate_result',return_value=(summary(),dict(source_sha256={}))):
            m=control.Controller(Path(t)/'control','101');commands=[]
            def command(args):
                commands.append(args)
                return '' if args[0]=='squeue' else '101|COMPLETED|0:0' if args[0]=='sacct' else '102'
            m.command=command;m.tick()
            self.assertEqual(m.state['stage'],1);self.assertEqual(m.state['job'],'102')
            self.assertIn('development',m.state['results'])
            (m.root/'STOP').touch();m.tick();self.assertEqual(m.state['status'],'stopped')
            self.assertEqual(len([a for a in commands if a[0]=='sbatch']),1)

    def test_result_integrity_and_stale_attempt_rejected(self):
        with tempfile.TemporaryDirectory() as t:
            root=Path(t);(root/'checkpoints').mkdir()
            p=root/'checkpoints/state_000001.pt';p.write_bytes(b'fixture')
            (root/'checkpoints/latest.json').write_text(json.dumps(dict(generation=1,file=p.name,sha256=control.sha(p))))
            manifest=dict(settings=dict(diagnostic=False,mode='eval',eval_seeds=[202,303]),source_sha256={})
            (root/'manifest.json').write_text(json.dumps(manifest));(root/'summary.json').write_text(json.dumps(summary()))
            (root/'events_test.jsonl').write_text(json.dumps(dict(event='attempt_start',slurm_job_id='101'))+'\n')
            self.assertEqual(control.validate_result(control.plan()[0],root,'101')[0]['status'],'completed')
            with self.assertRaises(ValueError):control.validate_result(control.plan()[0],root,'102')
            p.write_bytes(b'changed')
            with self.assertRaises(ValueError):control.validate_result(control.plan()[0],root,'101')


if __name__=='__main__':unittest.main()
