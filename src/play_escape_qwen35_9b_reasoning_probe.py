"""새 힌트 연동과 4192토큰 출력 상한의 동결 평가."""

import copy
import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import time
from types import SimpleNamespace
import uuid

import torch
from transformers import AutoTokenizer

import escape_adaptive_ppo as mixed
import escape_adaptive_thinking as adaptive
import escape_hint_thinking as probe
import play_escape_qwen35_9b_adaptive_base as baseline

followup = mixed.followup
goal, runner = followup.goal, followup.runner
REFERENCE_RUN = goal.LOG_ROOT/'ppo_adaptive/20261126_020548_5d88c427'
REFERENCE_SHA256 = '7cf3ca01fe066bd6bb22918b814c9c8db8af8f21c43529b9a564a0100a7610d5'
SETTING_KEYS = (*goal.EVAL_KEYS, 'seed', 'reward_mode', 'repeat_penalty', 'repeat_threshold',
    'input_protocol', 'adaptive_thinking', 'reasoning_trigger', 'thinking',
    'structured_prompt', 'concise_thinking', 'thinking_budget', 'action_budget')


read_reference = baseline.read_reference


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--policy', choices=['032','base'], default='032')
    parser.add_argument('--reasoning_policy', choices=['hint','failure'], default='hint')
    parser.add_argument('--on_tokens', type=int, choices=[2048,4192], default=4192)
    parser.add_argument('--check', action='store_true', help='가중치/GPU 없는 사전 검사')
    parser.add_argument('--eval_turns', type=int, default=2048)
    parser.add_argument('--eval_seeds', type=int, nargs='+', default=[202,303])
    parser.add_argument('--log_dir', type=Path, default=goal.LOG_ROOT/'reasoning_probe')
    args = parser.parse_args(argv)
    if not 1 <= args.eval_turns <= 2048 or any(not 0 <= s < 2**32 for s in args.eval_seeds):
        parser.error('eval_turns1~2048, seed0~2**32-1 범위를 사용하세요')
    if len(set(args.eval_seeds)) != len(args.eval_seeds):
        parser.error('평가 seed를 중복 지정하지 마세요')
    if not args.check and not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU 평가는 Slurm에서만 실행합니다. CPU 검사는 --check')
    return args


def evaluation_settings(reference, args):
    settings = {key:reference['settings'][key] for key in SETTING_KEYS}
    settings.update(eval_turns=args.eval_turns, eval_seeds=args.eval_seeds,
        reasoning_policy=args.reasoning_policy,on_tokens=args.on_tokens,
        reasoning_trigger=None if args.reasoning_policy=='hint' else 3,
        max_new_tokens=args.on_tokens,context_limit=probe.INPUT_TOKENS+args.on_tokens)
    return SimpleNamespace(**settings)


def validate_conditions(reference, settings, reward):
    if settings.reasoning_policy not in ('hint','failure') or settings.on_tokens not in (2048,4192):
        raise ValueError('허용하지 않은 추론 설정입니다')
    if settings.max_new_tokens != settings.on_tokens or settings.context_limit != probe.INPUT_TOKENS+settings.on_tokens:
        raise ValueError('출력/입력 예산이 다릅니다')
    expected_trigger = None if settings.reasoning_policy=='hint' else 3
    if settings.reasoning_trigger != expected_trigger:
        raise ValueError('전환 기준이 선택한 정책과 다릅니다')
    original = copy.copy(settings)
    original.reasoning_trigger = reference['settings']['reasoning_trigger']
    original.max_new_tokens = reference['settings']['max_new_tokens']
    original.context_limit = reference['settings']['context_limit']
    return baseline.validate_conditions(reference,original,reward)


def archive_sources(root, legacy_reference):
    hashes = baseline.archive_sources(root, legacy_reference)
    for name in ('src/escape_hint_thinking.py',
                 'src/play_escape_qwen35_9b_reasoning_probe.py',
                 'tests/test_escape_hint_thinking.py',
                 'scripts/run_escape_qwen35_9b_reasoning_probe.sh',
                 'docs/QWEN35_9B_REASONING_PROBE.md'):
        path = goal.WORKSPACE/name
        dest = root/'source'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
        hashes[name] = goal.sha256(path)
    shutil.copy2(REFERENCE_RUN/'manifest.json',root/'paired_reference_manifest.json')
    return hashes



def main(argv=None):
    args = parse_args(argv)
    reference = read_reference()
    legacy_reference = goal.read_reference()
    snapshot = goal.verified_snapshot()
    settings = evaluation_settings(reference,args)
    game_path = runner.REPO_DIR/'data/game1-1-easy.yaml'
    reward = probe.new_episode(game_path,settings).tracker.settings()
    paired = validate_conditions(reference,settings,reward)
    adapter_loaded = args.policy == '032'
    origin = dict(mode='base_model',checkpoint=None,adapter_loaded=False,own_ppo_updates=0)
    if adapter_loaded:
        _, origin = mixed.read_checkpoint(mixed.DEFAULT_POLICY,reference,'policy')
        origin = dict(origin,mode='frozen_checkpoint_evaluation',adapter_loaded=True)
    policy_kind = 'checkpoint_032' if adapter_loaded else 'base_model'
    if not args.check and not torch.cuda.is_available():
        raise RuntimeError('Slurm GPU를 찾을 수 없습니다')
    torch.set_num_threads(2)
    root = args.log_dir/(runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    manifest = dict(model=goal.MODEL_ID,revision=goal.REVISION,game=reference['game'],
        mode='evaluation_only',policy_kind=policy_kind,
        policy_origin=origin,
        planned_train_turns=0,training_updates=0,thinking=True,thinking_mode='adaptive',
        generation_protocol=probe.MODE,input_protocol=settings.input_protocol,
        instruction=adaptive.instruction(True),instruction_by_mode=reference['instruction_by_mode'],
        adaptive_reasoning=probe.policy_settings(settings),memo=reference['memo'],
        base_instruction=runner.USER_INSTRUCTION,reward=reward,settings=vars(settings),
        invocation={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        source_sha256=archive_sources(root,legacy_reference),packages=runner.package_versions(),
        model_verification_sha256=goal.sha256(goal.VERIFICATION),
        comparison_reference=dict(run=str(REFERENCE_RUN),manifest_sha256=REFERENCE_SHA256,
            phase='before',policy='checkpoint_032',unchanged_eval_settings_match=paired,
            changed=dict(reasoning_policy=settings.reasoning_policy,on_tokens=settings.on_tokens,policy=args.policy),
            original_base_run=str(goal.LOG_ROOT/'adaptive_base/20261126_131622_d3882e87')),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),gpu=None if args.check else torch.cuda.get_device_name())
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Reasoning probe evaluation run:',root,flush=True)
    if args.check:
        tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        modes = probe.cpu_inputs(tokenizer,settings,game_path)
        result = dict(check='passed',model_weights_loaded=False,gpu_used=False,adapter_loaded=False,
            optimizer_created=False,training_updates=0,adaptive_inputs=modes,
            on_mode_uses_synthetic_state_for_cpu_check=True,
            settings=vars(settings),comparison_reference=manifest['comparison_reference'],
            reward=reward,source_sha256=manifest['source_sha256'])
        (root/'preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    began = time.monotonic()
    reason, evaluations, last_step = 'error', [], {}
    def stop(signum,frame):raise KeyboardInterrupt(f'Signal {signum}')
    previous = signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
            if event == 'step':
                last_step.update({k:fields[k] for k in ('phase','seed','turn','key_steps',
                    'tools_collected','actual_escape','thinking','adaptive_reasoning')})
            if event == 'evaluation':evaluations.append(fields)
            stream.write(json.dumps(dict(event=event,timestamp_kst=runner.now(),**fields),
                ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush()
        log('start',**manifest)
        try:
            tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
            model,audit = runner.load_text_model(snapshot)
            if adapter_loaded:
                model,targets = followup.trainer.attach_lora(model,8)
                followup.restore_adapter(model,mixed.DEFAULT_POLICY)
                model.requires_grad_(False)
                model.eval()
            else:
                baseline.freeze_base(model)
            if any(p.requires_grad for p in model.parameters()):
                raise ValueError('평가 모델이 동결되지 않았습니다')
            generation = runner.make_generation_config(tokenizer,model,dict(
                max_new_tokens=settings.max_new_tokens,do_sample=True,temperature=settings.temperature,
                top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
            log('model_ready',loading_info=audit,generation=generation.to_dict(),
                adapter_loaded=adapter_loaded,trainable_parameters=0,optimizer_created=False)
            # 기존 수집기를 사용하되 턴별 모드/출력 예산만 새 규칙으로 선택한다.
            probe.evaluate(model,tokenizer,generation,settings,log,game_path)
            reason = 'completed'
        except KeyboardInterrupt:
            reason = 'interrupted'
            raise SystemExit(130)
        except Exception as error:
            log('error',error_type=type(error).__name__,message=str(error))
            raise
        finally:
            summary = dict(reason=reason,mode='evaluation_only',policy_kind=policy_kind,
                model=goal.MODEL_ID,revision=goal.REVISION,thinking_mode='adaptive',
                evaluations=evaluations,last_step=last_step,training_updates=0,completed_train_turns=0,
                adapter_loaded=adapter_loaded,elapsed_seconds=time.monotonic()-began,
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                comparison_reference=manifest['comparison_reference'])
            (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
            log('end',**summary)
            signal.signal(signal.SIGTERM,previous)


if __name__ == '__main__':main()
