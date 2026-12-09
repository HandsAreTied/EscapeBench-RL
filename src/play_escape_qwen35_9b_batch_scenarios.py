"""세 환경 처음부터 매 턴 Plan+Action을 사용하는 RL 이전 기준선 배치 평가."""
import argparse
import copy
from contextlib import contextmanager
import gc
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
import uuid

import torch
from transformers import StoppingCriteriaList
import play_escape_qwen35_9b_batch_probe as batch
import escape_loop_reward as loop_reward
import escape_repeat_reward as repeat_reward

base = batch.base
GAMES = tuple(base.SCENARIOS)
GLOBAL_NAMES = ('bag', 'count', 'completed_acts')


def completed_item_signature(game):
    # 3-2의 제거된 pipe는 state가 len(states)까지 증가한다. 원본 상태를 바꾸지 않는다.
    def entity(obj):
        if 0 <= obj.current_state < len(obj.states):
            state = obj.states[obj.current_state]
        elif (obj.current_state == len(obj.states) and obj.states
              and not obj.visible and getattr(obj, 'interactable', None) is False):
            state = {'removed_after_final_state': obj.states[-1]}
        else:
            raise ValueError('활성 객체의 상태 인덱스가 범위를 벗어났습니다')
        return obj.current_state, obj.visible, getattr(obj, 'interactable', None), state
    state = dict(scenes={name:dict(visible=scene.visible,
        items={n:entity(w['item']) for n,w in scene.items.items()},
        tools={n:entity(w['tool']) for n,w in scene.tools.items()}) for name,scene in game.scenes.items()},
        bag={name:entity(tool) for name,tool in base.runner.global_vars.bag.tools.items()})
    return hashlib.sha256(json.dumps(state,sort_keys=True).encode()).hexdigest()


@contextmanager
def completed_item_tracking():
    # 이 실행기의 순차 환경 처리 구간에서만 교체하고 예외에도 기존 별칭을 복원한다.
    modules=(loop_reward, repeat_reward)
    previous=[m.world_signature for m in modules]
    try:
        for m in modules:m.world_signature=completed_item_signature
        yield
    finally:
        for m,value in zip(modules,previous):m.world_signature=value


def fresh_template(game, cfg):
    """실제 초기 환경만 만들고 이전 프로세스 전역 상태는 복원한다."""
    gv = base.runner.global_vars
    previous = {k: getattr(gv, k) for k in GLOBAL_NAMES}
    try:
        with base.scenario_context(game), completed_item_tracking():
            episode = base.probe.new_episode(base.paths(game)[0], cfg)
            template = copy.deepcopy((episode, {k: getattr(gv, k) for k in GLOBAL_NAMES}, batch.FailureLedger()))
            assert episode.turn == 0 and gv.count.key_steps == 0
            assert not base.runner.actual_escape(episode.game)
            return template
    finally:
        for k, value in previous.items():
            setattr(gv, k, value)


class ScenarioBranch(batch.Branch):
    def __init__(self, game, seed, template):
        super().__init__('numbered_find_plan', seed, template, game=game)
        self.id = f'{game}_{seed}'
        # 게임 순서나 배치 구성 변경이 다른 시행의 난수열을 바꾸지 않게 한다.
        self.generator_seed = int.from_bytes(hashlib.sha256(self.id.encode()).digest()[:8], 'big') % (2**63)

    @contextmanager
    def activate(self):
        with super().activate(), completed_item_tracking():
            yield

    def commit(self, prepared, decoded, response, seconds, log=None):
        def with_game(event, **fields):
            log(event, game=self.game_name, generator_seed=self.generator_seed, **fields)
        result = super().commit(prepared, decoded, response, seconds, with_game if log else None)
        return dict(result, game=self.game_name, generator_seed=self.generator_seed)

    def finished(self, turns):
        return self.episode.turn >= turns or bool(self.steps and self.steps[-1]['actual_escape'])

    def result(self, turns, reason):
        with self.activate():
            ep = self.episode.summary()
        status = ('escaped' if ep['actual_escape'] else 'turn_limit' if self.episode.turn >= turns
                  else 'censored_error' if reason == 'error' else 'censored_time')
        return dict(branch_id=self.id, game=self.game_name, seed=self.seed, generator_seed=self.generator_seed,
                    start_turn=self.start_turn, turns=self.episode.turn, planned_turns=turns, status=status,
                    key_steps=ep['key_steps'], total_key_steps=base.SCENARIOS[self.game_name][3],
                    actual_escape=ep['actual_escape'], saved_plan=self.saved_plan, episode=ep)


def make_branches(games, seeds, cfg):
    templates = {game: fresh_template(game, cfg) for game in games}
    return [ScenarioBranch(game, seed, templates[game]) for seed in seeds for game in games]


def prepare_round(branches, tokenizer, cfg, turns):
    groups = {False: [], True: []}
    for b in branches:
        if not b.finished(turns):
            p = b.prepare(tokenizer, cfg)
            groups[p['selected'].thinking].append(p)
    # 입력 길이가 비슷한 행을 묶어 padding 낭비를 줄인다. 라운드당 한 턴씩 진행한다.
    for rows in groups.values():
        rows.sort(key=lambda p: (len(p['ids']), p['branch'].id))
    return groups


class BatchSizing:
    def __init__(self, maximum=12, target=.82):
        self.maximum, self.target = maximum, target
        self.caps = {False: min(4, maximum), True: min(2, maximum)}

    def oom(self, thinking, actual_size):
        if actual_size <= 1:
            raise RuntimeError('입력 하나도 GPU 메모리에 들어가지 않습니다')
        self.caps[thinking] = max(1, actual_size//2)

    def observe(self, thinking, actual_size, stats):
        # 예약 캐시와 다른 프로세스의 메모리를 구분해 실사용 피크로 조절한다.
        other = max(0, stats['device_used_bytes']-stats['reserved_bytes'])
        fraction = (stats['peak_allocated_bytes']+other)/stats['total_bytes']
        cap = self.caps[thinking]
        if fraction > self.target+.03:
            cap = max(1, cap-2)
        elif fraction < self.target-.05 and actual_size == cap:
            cap = min(self.maximum, cap+2)
        self.caps[thinking] = cap
        return fraction


def try_generate(model, tokenizer, generation, prepared, deadline, device='cuda'):
    """OOM의 traceback이 해제된 뒤 호출자가 캐시를 비우고 재시도하게 한다."""
    states = [p['branch'].generator.get_state() for p in prepared]
    try:
        return batch.generate_batch(model, tokenizer, generation, prepared, device=device, deadline=deadline)
    except torch.cuda.OutOfMemoryError:
        for p, state in zip(prepared, states):
            p['branch'].generator.set_state(state)
        return None
    except batch.GenerationDeadline:
        for p, state in zip(prepared, states):
            p['branch'].generator.set_state(state)
        raise


def memory_stats():
    return dict(batch.memory_stats(), allocated_bytes=torch.cuda.memory_allocated(),
                reserved_bytes=torch.cuda.memory_reserved())


def utilization():
    """할당 장치만 조회한다. 조회 실패는 평가 실패로 만들지 않는다."""
    try:
        device_uuid = str(torch.cuda.get_device_properties(0).uuid)
        query = subprocess.run(['nvidia-smi', '-i', device_uuid,
            '--query-gpu=utilization.gpu,utilization.memory', '--format=csv,noheader,nounits'],
            capture_output=True, text=True, timeout=3, check=True)
        gpu, memory = query.stdout.strip().split(',')
        return dict(gpu_util_percent=int(gpu), memory_util_percent=int(memory))
    except (AttributeError, ValueError, OSError, subprocess.SubprocessError) as error:
        return dict(utilization_unavailable=type(error).__name__)


def smoke_inputs(branches, tokenizer, cfg, thinking):
    # 각 게임 한 행씩, 실제 게임/참조 힌트로 ON/OFF 둘 다 검증한다.
    selected = {}
    for b in branches:
        selected.setdefault(b.game_name, b)
    clones = [copy.deepcopy(b) for b in selected.values()]
    for b in clones:
        if thinking:
            b.episode.hints.active = dict(reference_index=0, text='CPU/GPU validation fixture.', kind='fixture')
            b.episode.hints.remaining = b.episode.hints.window_turns
        else:
            b.episode.hints.active = None
            b.episode.hints.remaining = 0
    return [b.prepare(tokenizer, cfg) for b in clones]


def gpu_smoke(model, tokenizer, generation, branches, cfg, deadline, log):
    for thinking in (False, True):
        prepared = smoke_inputs(branches, tokenizer, cfg, thinking)
        config = copy.deepcopy(generation)
        config.max_new_tokens = 12
        config.do_sample = False
        config.return_dict_in_generate = True
        config.output_scores = True
        timer = batch.WallDeadline(deadline)
        timer.check()
        inputs = batch.padded_inputs(prepared, tokenizer.pad_token_id, 'cuda')
        with torch.inference_mode():
            together = model.generate(**inputs, generation_config=config,
                                      stopping_criteria=StoppingCriteriaList([timer]))
            singles = [model.generate(**batch.padded_inputs([p], tokenizer.pad_token_id, 'cuda'),
                       generation_config=config, stopping_criteria=StoppingCriteriaList([timer])) for p in prepared]
        metrics = batch.compare_greedy_scores(together, singles, inputs['input_ids'].shape[1], prepared, config.eos_token_id)
        passed = all(m['passed'] for m in metrics)
        log('gpu_smoke', thinking=thinking, games=[p['branch'].game_name for p in prepared],
            passed=passed, metrics=metrics, **memory_stats())
        if not passed:
            raise ValueError('세 환경 GPU 배치/단독 분포 검증 실패')


def archive(root, games):
    hashes = {}
    for game in games:
        hashes.update(base.archive(root, game))
    for name in ('scripts/run_escape_qwen35_9b_batch_scenarios.sh', 'tests/test_escape_batch_scenarios.py',
                 'tests/test_escape_batch_probe.py', 'docs/BATCH_SCENARIOS.md'):
        path = base.WORKSPACE/name
        dest = root/'source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        hashes[name] = base.goal.sha256(path)
    return hashes


def summary(branches, args, reason, elapsed, total_tokens, generation_seconds):
    evaluations = [b.result(args.turns, reason) for b in branches]
    counts = {}
    for game in args.games:
        rows = [r for r in evaluations if r['game']==game]
        counts[game] = dict(started=len(rows), escaped=sum(r['status']=='escaped' for r in rows),
                           turn_limit=sum(r['status']=='turn_limit' for r in rows),
                           censored=sum(r['status'].startswith('censored') for r in rows))
    turns = sum(r['turns'] for r in evaluations)
    return dict(reason=reason, elapsed_seconds=elapsed, evaluations=evaluations, counts_by_game=counts,
                training_updates=0, total_environment_turns=turns, generated_tokens=total_tokens,
                generation_seconds=generation_seconds,
                generation_tokens_per_second=total_tokens/generation_seconds if generation_seconds else None,
                environment_turns_per_minute=turns*60/elapsed if elapsed else None)


def main(argv=None):
    began = time.monotonic()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--games', nargs='+', choices=GAMES, default=list(GAMES))
    parser.add_argument('--seeds', nargs='+', type=int, default=[1601,1602,1603,1604])
    parser.add_argument('--turns', type=int, default=2048)
    parser.add_argument('--max_batch', type=int, default=12)
    parser.add_argument('--memory_target', type=float, default=.82)
    parser.add_argument('--soft_minutes', type=float, default=465)
    parser.add_argument('--hard_minutes', type=float, default=475)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--log_dir', type=Path, default=base.goal.LOG_ROOT/'batch_scenarios_baseline')
    args = parser.parse_args(argv)
    if (len(set(args.games))!=len(args.games) or len(set(args.seeds))!=len(args.seeds)
            or any(not 0<=seed<2**32 for seed in args.seeds) or not 1<=args.turns<=4096
            or not 1<=args.max_batch<=32 or not .5<=args.memory_target<=.88
            or not all(math.isfinite(v) for v in (args.soft_minutes,args.hard_minutes))
            or not 0<args.soft_minutes<args.hard_minutes):
        parser.error('잘못된 게임/seed/턴/배치/메모리/시간 설정')
    if not args.check and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        parser.error('GPU 실행은 Slurm 할당에서만 가능합니다. CPU 검증은 --check를 사용하세요')
    deadline = began+args.hard_minutes*60
    torch.set_num_threads(4)
    cfg = base.settings(args.turns,0)
    snapshot = base.goal.verified_snapshot()
    tokenizer = base.AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    branches = make_branches(args.games,args.seeds,cfg)
    root = args.log_dir/(base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    manifest = dict(mode='full_episode_frozen_batch_baseline',model=base.goal.MODEL_ID,revision=base.goal.REVISION,
        policy_kind='base_model',adapter_loaded=False,checkpoint=None,training_updates=0,
        games=args.games,seeds=args.seeds,branches=[dict(id=b.id,game=b.game_name,seed=b.seed,
        generator_seed=b.generator_seed) for b in branches],start_turn=0,source_trajectory=None,
        settings=vars(cfg),turns=args.turns,max_batch=args.max_batch,memory_target=args.memory_target,
        soft_minutes=args.soft_minutes,hard_minutes=args.hard_minutes,compute_dtype='float32',
        instruction_by_mode={name:batch.plan_instruction(on) for name,on in [('off',False),('on',True)]},
        plan=dict(update='every_turn',max_chars=batch.PLAN_MAX_CHARS,clear='NONE',extra_calls=0),
        hints=dict(policy='destination_and_target; craft_destination_only',stuck_turns=50,window_turns=10,
                   reasoning='first_exposure_only',references={g:str(base.paths(g)[1]) for g in args.games}),
        public_name_alias={'game2-1-easy':{'fragment':'fragment 1'}},
        progress_tracking='removed_final_items_signature_wrapper; unchanged_original_engine',
        terminal_spec={g:dict(zip(('scene','item','state','total_key_steps'),base.SCENARIOS[g])) for g in args.games},
        sampling='temperature0.7_independent_sha256_game_seed_generators',
        scheduler='one_turn_per_live_branch_per_round; separate_ON_OFF; input_length_order',
        reward_usage='logging_and_hint_tracking_only; no_numeric_reward_input; no_updates',
        source_sha256=archive(root,args.games),packages=base.runner.package_versions(),
        model_verification_sha256=base.goal.sha256(base.goal.VERIFICATION),slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        limitations='No resume; time-censored branches are not escaped or turn-limit failures. Scenario2-1 is development data.')
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Batch scenarios baseline:',root,flush=True)
    if args.check:
        checks=[]
        for thinking in (False,True):
            for p in smoke_inputs(branches,tokenizer,cfg,thinking):
                assert p['selected'].thinking==thinking
                assert len(p['ids'])<=3840
                checks.append(dict(game=p['branch'].game_name,thinking=thinking,tokens=len(p['ids']),
                                   hint=p['hint'],prompt_sha256=hashlib.sha256(p['prompt'].encode()).hexdigest()))
        initial=[dict(branch_id=b.id,turn=b.episode.turn,plan=b.saved_plan,
                      tokens=len(b.prepare(tokenizer,cfg)['ids'])) for b in branches]
        (root/'preflight.json').write_text(json.dumps(dict(check='passed',gpu_used=False,
            model_weights_loaded=False,branches=initial,modes=checks),ensure_ascii=False,indent=2))
        print(json.dumps(dict(check='passed',branches=len(initial),modes=checks)),flush=True)
        return
    reason='error';batch_id=0;total_tokens=0;generation_seconds=0.;telemetry_tick=-float('inf')
    sizing=BatchSizing(args.max_batch,args.memory_target)
    def stop(signum,frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    previous=signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
            stream.write(json.dumps(dict(event=event,timestamp_kst=base.runner.now(),**fields),
                                    ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        log('start',**manifest)
        try:
            model,audit=base.runner.load_text_model(snapshot)
            model.float();base.goal.freeze_base_model(model)
            if any(p.requires_grad for p in model.parameters()) or getattr(model,'peft_config',None):
                raise ValueError('동결 원본 모델만 허용합니다')
            generation=base.runner.make_generation_config(tokenizer,model,dict(max_new_tokens=4192,
                do_sample=False,top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
            gpu_smoke(model,tokenizer,generation,branches,cfg,deadline,log)
            for b in branches:b.generator=torch.Generator(device='cuda').manual_seed(b.generator_seed)
            log('model_ready',trainable_parameters=0,compute_dtype=str(next(model.parameters()).dtype),loading_info=audit)
            while True:
                if all(b.finished(args.turns) for b in branches):reason='completed';break
                if time.monotonic()-began>=args.soft_minutes*60:reason='soft_time_limit';break
                groups=prepare_round(branches,tokenizer,cfg,args.turns)
                for thinking,pending in groups.items():
                    while pending:
                        if time.monotonic()-began>=args.soft_minutes*60:raise TimeoutError('새 배치 시간 제한')
                        selected=pending[:sizing.caps[thinking]]
                        tick=time.monotonic();torch.cuda.reset_peak_memory_stats()
                        try:
                            responses=try_generate(model,tokenizer,generation,selected,deadline)
                        except batch.GenerationDeadline:
                            log('time_interrupted_batch',batch_id=batch_id,thinking=thinking,
                                branch_ids=[p['branch'].id for p in selected],environment_actions=0)
                            raise
                        if responses is None:
                            sizing.oom(thinking,len(selected));gc.collect();torch.cuda.empty_cache()
                            log('oom_retry',batch_id=batch_id,thinking=thinking,next_cap=sizing.caps[thinking]);continue
                        seconds=time.monotonic()-tick;stats=memory_stats()
                        for p,(decoded,response) in zip(selected,responses):
                            p['branch'].commit(p,decoded,response,seconds,log)
                        del pending[:len(selected)]
                        tokens=sum(len(response) for _,response in responses)
                        total_tokens+=tokens;generation_seconds+=seconds
                        fraction=sizing.observe(thinking,len(selected),stats)
                        telemetry={}
                        if time.monotonic()-telemetry_tick>=30:
                            telemetry=utilization();telemetry_tick=time.monotonic()
                        log('batch',batch_id=batch_id,thinking=thinking,size=len(selected),seconds=seconds,
                            branch_ids=[p['branch'].id for p in selected],total_generated_tokens=tokens,
                            padded_input_tokens=max(len(p['ids']) for p in selected)*len(selected),
                            actual_input_tokens=sum(len(p['ids']) for p in selected),
                            next_cap=sizing.caps[thinking],working_memory_fraction=fraction,**stats,**telemetry)
                        progress={g:[b.episode.turn for b in branches if b.game_name==g] for g in args.games}
                        print(f'batch={batch_id} size={len(selected)} thinking={thinking} seconds={seconds:.1f} '
                              f'VRAM={stats["device_used_fraction"]:.1%} working={fraction:.1%} turns={progress}',flush=True)
                        batch_id+=1
        except batch.GenerationDeadline:
            reason='generation_time_limit'
        except TimeoutError:
            reason='soft_time_limit'
        except KeyboardInterrupt:
            reason='interrupted';raise SystemExit(130)
        except Exception as error:
            log('error',error_type=type(error).__name__,message=str(error));raise
        finally:
            report=summary(branches,args,reason,time.monotonic()-began,total_tokens,generation_seconds)
            (root/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
            log('end',**report);signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':
    main()
