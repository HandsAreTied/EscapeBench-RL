"""성공한 선택적 Reasoning 조건을 유지하는 9B LoRA PPO. GPU 제출은 사용자 담당."""

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import signal
import sys
import time
import uuid

import torch
from torch import nn
from transformers import AutoTokenizer

import play_escape_qwen35_9b_goal as goal
from escape_ppo_resume import save_checkpoint

import train_escape_ppo_qwen35_9b as pilot
from escape_input_protocol import PROTOCOL
import escape_adaptive_thinking as adaptive_eval
from escape_ppo_resume import restore_adapter, restore_training, restore_rng

import train_escape_ppo_qwen35_9b_followup as followup
import escape_adaptive_ppo as adaptive_ppo

trainer, runner = goal.trainer, goal.runner
read_checkpoint = adaptive_ppo.read_checkpoint
collect_rollout = adaptive_ppo.collect_rollout
new_episode = followup.new_episode
episode_factory = followup.episode_factory


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--resume', type=Path)
    source.add_argument('--init_policy', type=Path)
    source.add_argument('--eval_checkpoint', type=Path)
    parser.add_argument('--reset_episode_on_resume', action='store_true')
    parser.add_argument('--smoke', action='store_true', help='기존 보상/힌트/전환 기준을 유지한 짧은 연결 진단')
    argv = sys.argv[1:] if argv is None else argv
    if '--help' in argv or '-h' in argv:
        parser.print_help()
        pilot.parse_args(['--help'])
    extra, remaining = parser.parse_known_args(argv)
    defaults = dict(updates=['64'], episode_turns=['2048'], eval_seeds=['202','303'],
                    log_dir=[str(goal.LOG_ROOT/'ppo_adaptive')])
    for key, values in defaults.items():
        if not any(a == '--'+key or a.startswith('--'+key+'=') for a in remaining):
            remaining += ['--'+key, *values]
    args = pilot.parse_args(remaining)
    for key, value in vars(extra).items():
        setattr(args, key, value)
    if not (args.resume or args.init_policy or args.eval_checkpoint):
        args.init_policy = adaptive_ppo.DEFAULT_POLICY
    if args.reset_episode_on_resume and not args.resume:
        parser.error('--reset_episode_on_resume에는 --resume가 필요합니다')
    # job1125의 전환/프롬프트/힌트/보상은 고정한다.
    for key, value in dict(reward_mode='repeat', repeat_penalty=-.01, repeat_threshold=3,
        input_protocol=PROTOCOL, adaptive_thinking=True, reasoning_trigger=3,
        thinking=True, concise_thinking=True, structured_prompt=True,
        thinking_budget=None, action_budget=None, max_new_tokens=2048, context_limit=5888).items():
        setattr(args, key, value)
    if args.smoke:
        args.updates, args.rollout_turns, args.episode_turns = 1, 8, 8
        args.eval_turns, args.eval_seeds = 8, [202]
    return args


def archive_sources(root, reference):
    hashes = followup.archive_sources(root, reference)
    for name in ('src/train_escape_ppo_qwen35_9b_adaptive.py','src/escape_adaptive_ppo.py',
                 'tests/test_escape_adaptive_ppo.py','scripts/run_escape_ppo_qwen35_9b_adaptive.sh',
                 'docs/PPO_QWEN35_9B_ADAPTIVE.md'):
        path = goal.WORKSPACE/name
        dest = root/'source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        hashes[name] = goal.sha256(path)
    return hashes


def main(argv=None):
    args=parse_args(argv)
    reference=goal.read_reference()
    path=goal.verified_snapshot()
    if not args.check and not torch.cuda.is_available():
        raise RuntimeError('Slurm GPU를 찾을 수 없습니다')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    game_path=runner.REPO_DIR/'data/game1-1-easy.yaml'
    root=args.log_dir/(runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    manifest=dict(model=goal.MODEL_ID,revision=goal.REVISION,game='game1-1-easy',
        instruction=adaptive_eval.instruction(True),
        input_protocol=args.input_protocol,base_instruction=runner.USER_INSTRUCTION,memo=reference['memo'],
        generation_protocol=adaptive_eval.MODE,
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        source_sha256=archive_sources(root,reference),reward=new_episode(game_path,args).tracker.settings(),
        packages=runner.package_versions(),slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        gpu=None if args.check else torch.cuda.get_device_name(),thinking=args.thinking,planned_train_turns=args.updates*args.rollout_turns,
        policy_origin=dict(mode='fresh_lora_on_base_model',model=goal.MODEL_ID,revision=goal.REVISION,
                           checkpoint=None,prior_4b_adapter_loaded=False),
        comparison_reference=dict(run=str(goal.REFERENCE_RUN),manifest_sha256=goal.REFERENCE_SHA256),
        algorithm='token PPO; response-only loss; GAE across actions; frozen base reference via disable_adapter',
        evaluation='paired pre/post seeds; same game, memo and hints; no held-out generalization claim',
        reward_change=False,training_protocol=adaptive_ppo.TRAINING_PROTOCOL,model_verification_sha256=goal.sha256(goal.VERIFICATION))
    if args.adaptive_thinking:
        manifest.update(thinking_mode='adaptive',adaptive_reasoning=dict(adaptive_eval.policy_settings(args.reasoning_trigger), training_allowed=True),
            instruction_by_mode={name:adaptive_eval.instruction(active) for name,active in [('off',False),('on',True)]})
    checkpoint=args.resume or args.init_policy or args.eval_checkpoint
    mode='resume' if args.resume else ('policy' if args.init_policy else 'evaluate')
    state,origin=(read_checkpoint(checkpoint,manifest,mode,args.reset_episode_on_resume)
                  if checkpoint else (None,None))
    if origin:
        manifest['policy_origin']=origin
    manifest['adaptive_comparison'] = dict(run=str(adaptive_ppo.REFERENCE_RUN),
        manifest_sha256=adaptive_ppo.REFERENCE_SHA256,
        scope='동일 선택적 전환/보상/힌트/메모; 추가 PPO 전후 같은 평가 seed',
        episode_turns=args.episode_turns, eval_seeds=args.eval_seeds,
        value_optimizer_reset=bool(args.init_policy))
    shutil.copy2(adaptive_ppo.REFERENCE_RUN/'manifest.json', root/'adaptive_reference_manifest.json')
    initial_updates=origin['completed_updates'] if args.resume else 0
    initial_turns=origin['completed_train_turns'] if args.resume else 0
    manifest.update(initial_updates=initial_updates,initial_train_turns=initial_turns,
                    mode='evaluation_only' if args.eval_checkpoint else 'training',
                    planned_train_turns=0 if args.eval_checkpoint else args.updates*args.rollout_turns)
    if args.check:
        result=goal.cpu_check(reference,args,path)
        tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
        result.update(legacy_initial_prompt_matches=result['initial_prompt_matches'],initial_prompt_matches=False)
        modes = adaptive_eval.cpu_inputs(new_episode(game_path,args),tokenizer,args)
        result.update(adaptive_inputs=modes,input_tokens=modes['off']['input_tokens'],
            prompt_sha256=modes['off']['prompt_sha256'],dropped_history_turns=modes['off']['dropped_history_turns'],
            initial_thinking=False,thinking_mode='adaptive',
            adaptive_reasoning=manifest['adaptive_reasoning'],instruction_by_mode=manifest['instruction_by_mode'],
            on_mode_uses_synthetic_failures_for_cpu_check=True)
        result['settings']=manifest['settings']
        result.update(reward=manifest['reward'],checkpoint=origin,source_sha256=manifest['source_sha256'],
                      instruction=manifest['instruction'],input_protocol=args.input_protocol,
                      thinking=args.thinking,adaptive_comparison=manifest['adaptive_comparison'],
                      generation_protocol=manifest['generation_protocol'],
                      training_protocol=adaptive_ppo.TRAINING_PROTOCOL,
                      planned_train_turns=manifest['planned_train_turns'],
                      model_weights_loaded=False,gpu_used=False)
        (root/'preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
        print(json.dumps(result,ensure_ascii=False,indent=2))
        print('Preflight run:',root,flush=True)
        return
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('9B PPO run:',root,flush=True)
    began=time.monotonic()
    before,after,updates,training_episodes=[],[],[],[]
    last_step={}
    completed_turns,completed_updates,reason=initial_turns,initial_updates,'error'
    def stop(signum,frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    previous_handler=signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
            if event == 'step':
                last_step.update({key:fields[key] for key in ('phase','turn','key_steps','tools_collected','actual_escape')})
                if args.adaptive_thinking:
                    last_step.update(thinking=fields['thinking'],adaptive_reasoning=fields['adaptive_reasoning'])
            stream.write(json.dumps(dict(event=event,timestamp_kst=runner.now(),**fields),
                                    ensure_ascii=False,allow_nan=False)+'\n')
            stream.flush()
        log('start',**manifest)
        try:
            tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
            base,audit=runner.load_text_model(path)
            # 9B도32개층의24 DeltaNet/8 attention이며 대상 수를 실제 구조에서 검증한다.
            model,targets=trainer.attach_lora(base,args.lora_rank)
            head=nn.Linear(base.config.hidden_size,1).to('cuda',dtype=torch.float32)
            nn.init.zeros_(head.weight)
            nn.init.zeros_(head.bias)
            parameters=[p for p in model.parameters() if p.requires_grad]
            optimizer=torch.optim.AdamW([
                dict(params=parameters,lr=args.learning_rate),
                dict(params=head.parameters(),lr=args.value_learning_rate)],eps=1e-5,weight_decay=0.)
            if args.resume:
                restore_training(model,head,optimizer,checkpoint,state)
            elif checkpoint:
                restore_adapter(model,checkpoint)
            if args.eval_checkpoint:
                model.requires_grad_(False)
                head.requires_grad_(False)
            generation=runner.make_generation_config(tokenizer,base,dict(
                max_new_tokens=args.max_new_tokens,do_sample=True,temperature=args.temperature,
                top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
            log('model_ready',model=goal.MODEL_ID,revision=goal.REVISION,loading_info=audit,
                lora_targets=targets,trainable_parameters=sum(p.numel() for p in parameters if p.requires_grad),
                generation=generation.to_dict(),value_head_zero=not bool(args.resume),
                optimizer_state_count=len(optimizer.state),restored_from=str(checkpoint) if checkpoint else None)
            factory=episode_factory(args)
            if args.eval_checkpoint:
                evaluate = adaptive_ppo.evaluate
                after=evaluate(model,head,tokenizer,generation,args,log,game_path,'checkpoint_eval',
                                       episode_factory=factory)
                reason='completed'
                return
            if not args.resume:
                before=adaptive_ppo.evaluate(model,head,tokenizer,generation,args,log,game_path,'before',
                                        episode_factory=factory)
            torch.manual_seed(args.seed)
            random.seed(args.seed)
            episode=new_episode(game_path,args,origin['next_episode_id'] if args.resume else 0)
            if args.resume:
                restore_rng(state)
                log('recovery',**origin)
            for local_update in range(args.updates):
                update=initial_updates+local_update
                samples,episode=collect_rollout(model,head,tokenizer,generation,episode,args,log,
                    game_path,update,training_episodes,final_update=local_update==args.updates-1)
                bootstrap=(0. if samples[-1]['terminal'] or samples[-1]['truncated'] else
                           adaptive_ppo.bootstrap_value(model,head,tokenizer,episode,args))
                print(f'PPO update={update} started; collected={(update+1)*args.rollout_turns}',flush=True)
                std=trainer.prepare_advantages(samples,bootstrap,args)
                stats=trainer.update_policy(model,head,optimizer,samples,args,log,update)
                stats.update(update=update,advantage_std=std,bootstrap=bootstrap,
                    collected_train_turns=(update+1)*args.rollout_turns,
                    task_reward=sum(s['reward'] for s in samples),
                    reasoning_on_turns=sum(s['thinking'] for s in samples),
                    reasoning_off_turns=sum(not s['thinking'] for s in samples),
                    reasoning_on_tokens=sum(len(s['old_values']) for s in samples if s['thinking']),
                    reasoning_off_tokens=sum(len(s['old_values']) for s in samples if not s['thinking']),
                    sampled_reference_kl=float(torch.cat([s['old_log_probs']-s['ref_log_probs'] for s in samples]).mean()))
                updates.append(stats)
                log('update',**stats)
                if not stats['optimizer_steps'] or not stats['adapter_delta_l2']>0:
                    raise RuntimeError('LoRA 업데이트가 발생하지 않았습니다')
                checkpoint=save_checkpoint(root,model,head,optimizer,samples,update,(update+1)*args.rollout_turns)
                completed_turns,completed_updates=(update+1)*args.rollout_turns,update+1
                log('checkpoint',update=update,path=str(checkpoint))
                print('Update:',json.dumps(stats),flush=True)
                del samples
            finished=dict(**episode.summary(),end_reason=trainer.episode_end_reason(episode,args) or 'segment_limit')
            training_episodes.append(finished)
            log('training_episode_end',**finished)
            after=adaptive_ppo.evaluate(model,head,tokenizer,generation,args,log,game_path,'after',
                                   episode_factory=factory)
            reason='completed'
        except KeyboardInterrupt:
            reason='interrupted'
            raise SystemExit(130)
        except Exception as error:
            log('error',error_type=type(error).__name__,message=str(error))
            raise
        finally:
            summary=dict(mode=manifest['mode'],initial_updates=initial_updates,
                training_protocol=adaptive_ppo.TRAINING_PROTOCOL,
                thinking=args.thinking,thinking_mode='adaptive' if args.adaptive_thinking else ('on' if args.thinking else 'off'),
                adaptive_reasoning=manifest.get('adaptive_reasoning'),last_step=last_step,
                generation_protocol=manifest['generation_protocol'],
                initial_train_turns=initial_turns,reason=reason,model=goal.MODEL_ID,revision=goal.REVISION,
                before=before,after=after,updates=updates,training_episodes=training_episodes,
                completed_updates=completed_updates,completed_train_turns=completed_turns,
                peak_gpu_allocated_gib=torch.cuda.max_memory_allocated()/2**30,
                peak_gpu_reserved_gib=torch.cuda.max_memory_reserved()/2**30,
                elapsed_seconds=time.monotonic()-began,
                note='완료 카운터는 저장된 checkpoint 기준. 작은 단일게임 LoRA PPO; 일반화는 미검증.')
            (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
            log('end',**summary)
            signal.signal(signal.SIGTERM,previous_handler)


if __name__=='__main__':
    main()
