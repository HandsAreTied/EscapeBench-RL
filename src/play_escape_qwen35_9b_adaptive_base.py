"""job1132와 같은 선택적 추론 조건의 원본9B 동결 대조 평가."""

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

import train_escape_ppo_qwen35_9b_adaptive as training_entry
import escape_adaptive_ppo as mixed
import escape_adaptive_thinking as adaptive

followup = mixed.followup
goal, runner = followup.goal, followup.runner
REFERENCE_RUN = goal.LOG_ROOT/'ppo_adaptive/20261126_020548_5d88c427'
REFERENCE_SHA256 = '7cf3ca01fe066bd6bb22918b814c9c8db8af8f21c43529b9a564a0100a7610d5'
SETTING_KEYS = (*goal.EVAL_KEYS, 'seed', 'reward_mode', 'repeat_penalty', 'repeat_threshold',
    'input_protocol', 'adaptive_thinking', 'reasoning_trigger', 'thinking',
    'structured_prompt', 'concise_thinking', 'thinking_budget', 'action_budget')


def read_reference():
    path = REFERENCE_RUN/'manifest.json'
    if goal.sha256(path) != REFERENCE_SHA256:
        raise ValueError('job1132 기준 manifest 해시가 다릅니다')
    reference = json.loads(path.read_text())
    if reference['model'] != goal.MODEL_ID or reference['revision'] != goal.REVISION:
        raise ValueError('기준 모델이 다릅니다')
    # 기존 정책과 비교할 실행 조건/공통 소스를 수정한 경우 조용히 진행하지 않는다.
    for name, digest in reference['source_sha256'].items():
        if name.endswith('.py') or name.startswith(('EscapeBench/', 'qwen35_env/')):
            if goal.sha256(goal.WORKSPACE/name) != digest:
                raise ValueError(f'기준 실행 소스 불일치: {name}')
    return reference


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true', help='가중치/GPU 없는 사전 검사')
    parser.add_argument('--eval_turns', type=int, default=2048)
    parser.add_argument('--eval_seeds', type=int, nargs='+', default=[202,303])
    parser.add_argument('--log_dir', type=Path, default=goal.LOG_ROOT/'adaptive_base')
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
    settings.update(eval_turns=args.eval_turns, eval_seeds=args.eval_seeds)
    return SimpleNamespace(**settings)


def validate_conditions(reference, settings, reward):
    for key in SETTING_KEYS:
        if key not in ('eval_turns','eval_seeds') and getattr(settings,key) != reference['settings'][key]:
            raise ValueError(f'평가 조건 불일치: {key}')
    if reward != reference['reward']:
        raise ValueError('보상 계측 조건이 다릅니다')
    instructions = {'off':adaptive.instruction(False),'on':adaptive.instruction(True)}
    if instructions != reference['instruction_by_mode']:
        raise ValueError('양 모드의 프롬프트가 다릅니다')
    expected = dict(reference['adaptive_reasoning'],training_allowed=False)
    if adaptive.policy_settings(settings.reasoning_trigger) != expected:
        raise ValueError('Reasoning 전환 규칙이 다릅니다')
    return all(getattr(settings,k) == reference['settings'][k] for k in ('eval_turns','eval_seeds'))


def archive_sources(root, legacy_reference):
    hashes = training_entry.archive_sources(root, legacy_reference)
    for name in ('src/play_escape_qwen35_9b_adaptive_base.py',
                 'tests/test_escape_adaptive_base.py',
                 'scripts/run_escape_qwen35_9b_adaptive_base.sh',
                 'docs/QWEN35_9B_ADAPTIVE_BASE.md'):
        path = goal.WORKSPACE/name
        dest = root/'source'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
        hashes[name] = goal.sha256(path)
    shutil.copy2(REFERENCE_RUN/'manifest.json',root/'paired_reference_manifest.json')
    return hashes


def freeze_base(model):
    if getattr(model,'peft_config',None) or any('lora_' in n for n,_ in model.named_parameters()):
        raise ValueError('원본 대조에는 LoRA 어댑터를 사용할 수 없습니다')
    model.requires_grad_(False)
    model.eval()
    if any(p.requires_grad for p in model.parameters()):
        raise ValueError('평가 모델이 동결되지 않았습니다')


def main(argv=None):
    args = parse_args(argv)
    reference = read_reference()
    legacy_reference = goal.read_reference()
    snapshot = goal.verified_snapshot()
    settings = evaluation_settings(reference,args)
    game_path = runner.REPO_DIR/'data/game1-1-easy.yaml'
    reward = followup.new_episode(game_path,settings).tracker.settings()
    paired = validate_conditions(reference,settings,reward)
    if not args.check and not torch.cuda.is_available():
        raise RuntimeError('Slurm GPU를 찾을 수 없습니다')
    torch.set_num_threads(2)
    root = args.log_dir/(runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    manifest = dict(model=goal.MODEL_ID,revision=goal.REVISION,game=reference['game'],
        mode='evaluation_only',policy_kind='base_model',
        policy_origin=dict(mode='base_model',checkpoint=None,adapter_loaded=False,own_ppo_updates=0),
        planned_train_turns=0,training_updates=0,thinking=True,thinking_mode='adaptive',
        generation_protocol=adaptive.MODE,input_protocol=settings.input_protocol,
        instruction=adaptive.instruction(True),instruction_by_mode=reference['instruction_by_mode'],
        adaptive_reasoning=adaptive.policy_settings(settings.reasoning_trigger),memo=reference['memo'],
        base_instruction=runner.USER_INSTRUCTION,reward=reward,settings=vars(settings),
        invocation={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        source_sha256=archive_sources(root,legacy_reference),packages=runner.package_versions(),
        model_verification_sha256=goal.sha256(goal.VERIFICATION),
        comparison_reference=dict(run=str(REFERENCE_RUN),manifest_sha256=REFERENCE_SHA256,
            phase='before',policy='checkpoint_032',paired_eval_settings_match=paired,
            changed='policy weights: original 9B without project LoRA vs checkpoint_032',
            additional_comparison_phase='after: checkpoint_064'),
        slurm_job_id=os.environ.get('SLURM_JOB_ID'),gpu=None if args.check else torch.cuda.get_device_name())
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Base adaptive evaluation run:',root,flush=True)
    if args.check:
        tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
        modes = adaptive.cpu_inputs(followup.new_episode(game_path,settings),tokenizer,settings)
        result = dict(check='passed',model_weights_loaded=False,gpu_used=False,adapter_loaded=False,
            optimizer_created=False,training_updates=0,adaptive_inputs=modes,
            on_mode_uses_synthetic_failures_for_cpu_check=True,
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
            freeze_base(model)
            generation = runner.make_generation_config(tokenizer,model,dict(
                max_new_tokens=settings.max_new_tokens,do_sample=True,temperature=settings.temperature,
                top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
            log('model_ready',loading_info=audit,generation=generation.to_dict(),
                adapter_loaded=False,trainable_parameters=0,optimizer_created=False)
            # job1132-before와 동일한 평가 루프다. 가치 헤드/optimizer/학습 호출은 만들지 않는다.
            mixed.evaluate(model,None,tokenizer,generation,settings,log,game_path,'base_eval')
            reason = 'completed'
        except KeyboardInterrupt:
            reason = 'interrupted'
            raise SystemExit(130)
        except Exception as error:
            log('error',error_type=type(error).__name__,message=str(error))
            raise
        finally:
            summary = dict(reason=reason,mode='evaluation_only',policy_kind='base_model',
                model=goal.MODEL_ID,revision=goal.REVISION,thinking_mode='adaptive',
                evaluations=evaluations,last_step=last_step,training_updates=0,completed_train_turns=0,
                adapter_loaded=False,elapsed_seconds=time.monotonic()-began,
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                comparison_reference=manifest['comparison_reference'])
            (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
            log('end',**summary)
            signal.signal(signal.SIGTERM,previous)


if __name__ == '__main__':main()
