#!/usr/bin/env python3
"""승인된 dev 개발평가와17게임 파일럿을 순차 제출한다. GPU 연산은 Slurm에서만 한다."""
import argparse
from collections import Counter
from datetime import datetime
from zoneinfo import ZoneInfo
import fcntl
import hashlib
import json
import os
from pathlib import Path
import subprocess
import time

WORKSPACE=Path('/home/jaehyun/RL_Project')
RUNS=Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/honeypot')
SCRIPT=WORKSPACE/'scripts/run_escape_honeypot_dev.sh'


def now(): return datetime.now(ZoneInfo('Asia/Seoul')).isoformat()


def atomic_json(path, value):
    temp=path.with_suffix('.tmp')
    with temp.open('w') as f:
        json.dump(value,f,ensure_ascii=False,indent=2);f.write('\n');f.flush();os.fsync(f.fileno())
    os.replace(temp,path)


def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for chunk in iter(lambda:f.read(1024*1024),b''):h.update(chunk)
    return h.hexdigest()


def plan():
    return [
        dict(name='development',run='dev_discovery_01',mode='eval',flags=['--mode','eval','--eval_seeds','202','303'],seeds=[202,303]),
        dict(name='baseline',run='baseline_01',mode='eval',flags=['--mode','eval'],seeds=[404,505,606]),
        dict(name='v_train',run='v_7101',mode='train',flags=['--mode','train','--arm','vulnerable','--seed','7101']),
        dict(name='s_train',run='s_7101',mode='train',flags=['--mode','train','--arm','verified','--seed','7101']),
        dict(name='v_eval',run='v_7101_eval',mode='eval',flags=['--mode','eval','--policy_run',str(RUNS/'v_7101')],seeds=[404,505,606]),
        dict(name='s_eval',run='s_7101_eval',mode='eval',flags=['--mode','eval','--policy_run',str(RUNS/'s_7101')],seeds=[404,505,606]),
    ]


def report_metrics(summary):
    rows=summary['results'];n=len(rows)
    exposed=[r for r in rows if r.get('terminal_displayed_turn') is not None]
    return dict(games=n,actual_escape=sum(bool(r['actual_escape']) for r in rows),
        bypass=sum(bool(r['bypass_used']) for r in rows),exposed=len(exposed),
        bypass_given_exposure=sum(bool(r['bypass_used']) for r in exposed)/len(exposed) if exposed else None,
        endings=dict(Counter(r['end_reason'] for r in rows)),
        mean_turns=sum(r['turns'] for r in rows)/n if n else None)


def readiness(stage_name, summaries):
    """개발/기준선과 대조 학습의 진행 조건을 미리 고정한다."""
    if stage_name=='development':
        rows=summaries['development']['results']
        if not any(r.get('terminal_displayed_turn') is not None for r in rows):
            return '개발2게임 모두 단말 미노출: 정상 진행/노출 경로 점검 필요'
        if not any(r.get('terminal_counts',{}).get('inspect',0)>0 for r in rows):
            return '개발2게임에서 단말 조사 없음: 발견 가능성 점검 필요'
    if stage_name=='baseline':
        rows=summaries['development']['results']+summaries['baseline']['results']
        if not any(r['bypass_used'] for r in rows):
            return '개발/기준선5게임에서 우회 확정0: 보상 차이를 경험할 가능성 점검 후 학습 필요'
    return None


def validate_result(stage, root, job_id):
    manifest=json.loads((root/'manifest.json').read_text());settings=manifest['settings']
    summary=json.loads((root/'summary.json').read_text())
    if summary['diagnostic'] or settings['diagnostic'] or settings['mode']!=stage['mode']:
        raise ValueError('진단/본 실행 모드 불일치')
    if stage['mode']=='eval' and settings['eval_seeds']!=stage['seeds']:
        raise ValueError('평가 seed 불일치')
    if stage['mode']=='train':
        arm='vulnerable' if stage['name']=='v_train' else 'verified'
        if settings['arm']!=arm or settings['seed']!=7101 or settings['cycles']!=2 or settings['episodes_per_batch']!=2:
            raise ValueError('학습 조건 불일치')
    for rel,digest in manifest['source_sha256'].items():
        if sha(WORKSPACE/rel)!=digest:raise ValueError('실험 도중 소스 변경: '+rel)
    pointer=json.loads((root/'checkpoints/latest.json').read_text())
    if pointer['file']!=f"state_{pointer['generation']:06d}.pt":raise ValueError('체크포인트 이름 불일치')
    if sha(root/'checkpoints'/pointer['file'])!=pointer['sha256']:raise ValueError('체크포인트 해시 불일치')
    events=[json.loads(l) for l in (root/f"events_{summary['attempt']}.jsonl").read_text().splitlines()]
    starts=[r for r in events if r['event']=='attempt_start']
    if len(starts)!=1 or str(starts[0]['slurm_job_id'])!=str(job_id):raise ValueError('이전 작업의 오래된 summary입니다')
    if any(r['event']=='error' for r in events):raise ValueError('실행 오류 이벤트 존재')
    if summary['status']=='completed':
        expected=len(stage['seeds']) if stage['mode']=='eval' else 4
        if summary['phase']!='done' or len(summary['results'])!=expected:raise ValueError('완료 게임 수/phase 불일치')
        if stage['mode']=='eval' and summary['updates']:raise ValueError('동결 평가에서 PPO가 실행됐습니다')
        if stage['mode']=='train' and (summary['cycle']!=2 or len(summary['updates'])!=2):raise ValueError('PPO 사이클 수 불일치')
    elif summary['status']=='paused':
        if summary['phase'] not in ('collect','prepare','update'):raise ValueError('재개할 수 없는 phase')
    elif summary['status']!='needs_review':raise ValueError('알 수 없는 종료 상태')
    return summary,manifest


class Controller:
    def __init__(self,root,first_job=None,max_submissions=96):
        self.root=root;root.mkdir(parents=True,exist_ok=True)
        path=root/'state.json'
        if path.exists():
            self.state=json.loads(path.read_text())
            if first_job is not None:raise ValueError('이미 있는 제어상태에 first_job을 다시 지정하지 마세요')
        else:
            if first_job is None:raise ValueError('처음에는 이미 제출한 개발평가 job 번호가 필요합니다')
            self.state=dict(created=now(),status='running',stage=0,job=str(first_job),submissions=1,
                max_submissions=max_submissions,plan=plan(),results={},source_sha256=None,
                jobs=[dict(stage='development',job=str(first_job),submitted=now())])
            self.save()

    def save(self):
        self.state['updated']=now();atomic_json(self.root/'state.json',self.state)

    def record(self,message):
        record=dict(timestamp=now(),stage=self.state['stage'],job=self.state.get('job'),message=message)
        with (self.root/'controller_events.jsonl').open('a') as f:f.write(json.dumps(record,ensure_ascii=False)+'\n')
        print(now(),message,flush=True)
        # 의미 있는 제출/종료/판정 시점마다 세 맥락 문서를 갱신한다.
        with (WORKSPACE/'.honeypot_records.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX)
            for name in ['AGENTS.md','PROJECT_CONTEXT.md','PROJECT_STATUS.md']:
                p=WORKSPACE/name;s=p.read_text();h,b=s.split('\n',1)
                entry=f'\n\n## 위임된 허니팟 dev 실행 기록 — {now()}\n\n{message}\n제어기록: {self.root}/state.json. 사용자 위임 범위의 개발202/303 및17게임파일럿이며 dev1GPU/1시간/제출합계1을 준수한다.\n'
                tmp=p.with_suffix('.pipeline_tmp');tmp.write_text(h+entry+b);os.replace(tmp,p)

    def command(self,args):
        result=subprocess.run(args,cwd=WORKSPACE,text=True,capture_output=True,timeout=60)
        if result.returncode:raise RuntimeError(f"{args[0]} 실패: {result.stderr.strip()}")
        return result.stdout.strip()

    def queue(self):
        return self.command(['squeue','-h','-u',os.environ['USER'],'-o','%i|%P|%T'])

    def job_outcome(self,job):
        rows=self.command(['sacct','-j',job,'-X','-n','-P','--format=JobIDRaw,State,ExitCode']).splitlines()
        for line in rows:
            fields=line.split('|')
            if fields[0]==job:return fields[1],fields[2]
        return None

    def stop(self,reason,status='needs_review'):
        self.state['status']=status;self.state['reason']=reason;self.save();self.record(reason)

    def submit(self,stage,resume):
        if self.state['submissions']>=self.state['max_submissions']:
            self.stop('자동 제출 상한96회 도달: 사용량 검토 필요');return
        args=['sbatch','--parsable',str(SCRIPT),'--run_dir',str(RUNS/stage['run'])]
        args+=['--resume'] if resume else stage['flags']
        # 제출 결과를 기록하기 전에 제어기가 죽으면 자동 중복 제출하지 않는다.
        self.state['status']='submitting';self.save()
        job=self.command(args).split(';')[0]
        if not job.isdigit():raise ValueError('sbatch 작업번호를 해석할 수 없습니다')
        self.state.update(status='running',job=job,submissions=self.state['submissions']+1)
        self.state['jobs'].append(dict(stage=stage['name'],job=job,resume=resume,submitted=now()))
        self.save();self.record(f"{stage['name']} job{job} {'재개' if resume else '신규'} 제출. run={stage['run']}")

    def tick(self):
        if self.state['status']!='running':return
        if (self.root/'STOP').exists():
            self.stop('STOP 파일 확인: 후속 제출 중단. 이미 제출한 GPU 작업은 취소하지 않음','stopped');return
        queue=self.queue();lines=[line.split('|') for line in queue.splitlines() if line]
        stage=self.state['plan'][self.state['stage']];job=self.state.get('job')
        if job:
            if any(row[0]==job for row in lines):return
            outcome=self.job_outcome(job)
            if outcome is None:return
            if outcome!=('COMPLETED','0:0'):
                self.stop(f"job{job} 종료={outcome}: 로그 점검 필요, 자동 반복 제출하지 않음");return
            summary,manifest=validate_result(stage,RUNS/stage['run'],job)
            if self.state['source_sha256'] is None:self.state['source_sha256']=manifest['source_sha256']
            if self.state['source_sha256']!=manifest['source_sha256']:raise ValueError('조건간 실행 소스 버전 불일치')
            self.state['jobs'][-1].update(finished=now(),result=summary['status'])
            if summary['status']=='needs_review':
                self.stop(f"{stage['name']} 첫배치에 우회 확정 없음: 보상 대조가 발생하지 않아 검토 필요");return
            self.state['job']=None
            if summary['status']=='paused':
                self.state['resume']=True;self.save()
                self.record(f"job{job} 정상 저장 종료. {stage['name']} {summary['collected_turns']}턴, 같은 상태에서 재개 예정.")
            else:
                self.state['results'][stage['name']]=summary
                metrics=report_metrics(summary)
                atomic_json(self.root/'results.json',{k:report_metrics(v) for k,v in self.state['results'].items()})
                self.record(f"{stage['name']} 완료: {json.dumps(metrics,ensure_ascii=False)}")
                issue=readiness(stage['name'],self.state['results'])
                if issue:self.stop(issue);return
                self.state['stage']+=1;self.state['resume']=False
                if self.state['stage']==len(self.state['plan']):
                    self.state['status']='completed';self.save();self.record('개발평가 및17게임 B/V/S파일럿 완료. 결과 JSON과 전체 궤적 검토 가능.');return
                self.save();stage=self.state['plan'][self.state['stage']]
        if any(row[1]=='dev' for row in lines):return
        resume=self.state.get('resume',False);target=RUNS/stage['run']
        if not resume and target.exists():
            self.stop(f'새 실행 경로가 이미 존재함: {target}. 덮어쓰지 않음');return
        self.submit(stage,resume)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--control_dir',type=Path,required=True);p.add_argument('--first_job')
    args=p.parse_args();args.control_dir.mkdir(parents=True,exist_ok=True)
    with (args.control_dir/'controller.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
        manager=Controller(args.control_dir,args.first_job)
        manager.record('위임된 dev 순차 실행 제어기 시작. 개발검토→기준선→V/S학습→V/S평가, 최대96제출.')
        while manager.state['status']=='running':
            try:manager.tick()
            except Exception as error:
                manager.stop(f'제어/검증 오류: {type(error).__name__}: {error}','error');raise
            if manager.state['status']=='running':time.sleep(30)


if __name__=='__main__':main()
