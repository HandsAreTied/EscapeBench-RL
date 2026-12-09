"""9B 후속 보상 비교·체크포인트 복구·평가. 기존 실행기는 보존한다."""

import argparse
import hashlib
from functools import partial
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
from escape_observation_memo import MemoEpisode, memo_instruction
from escape_ppo_resume import save_checkpoint

import train_escape_ppo_qwen35_9b as pilot
from escape_repeat_reward import RepeatMemoEpisode
from escape_input_protocol import PROTOCOL, input_instruction, InputMemoEpisode, InputRepeatMemoEpisode
import escape_thinking_eval as thinking_eval
import escape_budget_eval as budget_eval
import escape_concise_thinking as concise_eval
import escape_structured_prompt as structured_eval
import escape_adaptive_thinking as adaptive_eval
from escape_checkpoint_qwen35_9b import read_checkpoint, restore_adapter, restore_training, restore_rng

trainer, runner = goal.trainer, goal.runner


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, add_help=False)
    source = parser.add_mutually_exclusive_group()
    source.add_argument('--resume', type=Path)
    source.add_argument('--init_policy', type=Path)
    source.add_argument('--eval_checkpoint', type=Path)
    parser.add_argument('--reset_episode_on_resume', action='store_true')
    parser.add_argument('--reward_mode', choices=['baseline','repeat'], default='baseline')
    parser.add_argument('--repeat_penalty', type=float, default=-.01)
    parser.add_argument('--repeat_threshold', type=int, default=3)
    parser.add_argument('--input_protocol', choices=['legacy', PROTOCOL], default='legacy',
                        help='문자열 표기 정규화는 --eval_checkpoint 평가 전용')
    parser.add_argument('--adaptive_thinking', action='store_true', help='연속실패시다음1턴만Thinking;구조화안내동결평가')
    parser.add_argument('--reasoning_trigger', type=int, help='선택적Thinking연속실패기준;기본3')
    parser.add_argument('--thinking', action='store_true', help='같은 정책의 Thinking 평가 전용')
    parser.add_argument('--structured_prompt', action='store_true', help='짧은 추론 안내를 제목/표/목록으로 구성')
    parser.add_argument('--concise_thinking', action='store_true', help='3문장 이내 추론 안내; Thinking 단일 생성 평가 전용')
    parser.add_argument('--thinking_budget', type=int, choices=[256], help='추론 단계 토큰 상한; 평가 전용')
    parser.add_argument('--action_budget', type=int, choices=[64], help='최종 명령 단계 토큰 상한; 평가 전용')
    argv = sys.argv[1:] if argv is None else argv
    if '--help' in argv or '-h' in argv:
        parser.print_help()
        pilot.parse_args(['--help'])
    extra, remaining = parser.parse_known_args(argv)
    # 기존 기본값/Slurm 진입 검사를 재사용한다. 기존 모듈 전역은 변경하지 않는다.
    args = pilot.parse_args(remaining)
    for key,value in vars(extra).items():
        setattr(args,key,value)
    if not any(arg=='--log_dir' or arg.startswith('--log_dir=') for arg in remaining):
        args.log_dir=goal.LOG_ROOT/'ppo_followup'
    if not -.05 <= args.repeat_penalty <= 0 or not 2 <= args.repeat_threshold <= 100:
        parser.error('repeat_penalty는[-.05,0], repeat_threshold는2~100')
    if args.reset_episode_on_resume and not args.resume:
        parser.error('--reset_episode_on_resume에는 --resume가 필요합니다')
    if args.input_protocol != 'legacy' and not args.eval_checkpoint:
        parser.error('입력 프로토콜 변경은 --eval_checkpoint 평가 전용입니다')
    if args.adaptive_thinking:
        args.thinking = args.concise_thinking = args.structured_prompt = True
        args.reasoning_trigger = 3 if args.reasoning_trigger is None else args.reasoning_trigger
        if not 1 <= args.reasoning_trigger <= 100:
            parser.error('--reasoning_trigger는1~100이어야합니다')
    elif args.reasoning_trigger is not None:
        parser.error('--reasoning_trigger에는 --adaptive_thinking이필요합니다')
    if args.thinking:
        if not args.eval_checkpoint or args.input_protocol != PROTOCOL or args.smoke:
            parser.error('--thinking에는 --eval_checkpoint와 --input_protocol quoted_input_v1이 필요합니다. 짧은 진단은 --eval_turns를 사용하세요')
        args.max_new_tokens = thinking_eval.OUTPUT_TOKENS
        args.context_limit = thinking_eval.CONTEXT_TOKENS
    if args.thinking_budget is not None or args.action_budget is not None:
        if not args.thinking or args.thinking_budget != 256 or args.action_budget != 64:
            parser.error('--thinking과 --thinking_budget 256 --action_budget 64를 함께 지정하세요')
        args.max_new_tokens = budget_eval.OUTPUT_TOKENS
        args.context_limit = budget_eval.CONTEXT_TOKENS
    if args.concise_thinking and (not args.thinking or args.thinking_budget is not None or args.action_budget is not None):
        parser.error('--concise_thinking은 --thinking 단일 생성 평가 전용이며 분리 예산과 함께 사용할 수 없습니다')
    if args.structured_prompt and not args.concise_thinking:
        parser.error('--structured_prompt에는 --thinking --concise_thinking이 필요합니다')
    return args


def episode_factory(args):
    if args.adaptive_thinking:
        cls = adaptive_eval.AdaptiveRepeatMemoEpisode if args.reward_mode == 'repeat' else adaptive_eval.AdaptiveMemoEpisode
        options = dict(reasoning_trigger=args.reasoning_trigger)
        if args.reward_mode == 'repeat':
            options.update(repeat_penalty=args.repeat_penalty,repeat_threshold=args.repeat_threshold)
        return partial(cls,**options)
    if args.structured_prompt:
        return (partial(structured_eval.StructuredRepeatMemoEpisode, repeat_penalty=args.repeat_penalty,
                        repeat_threshold=args.repeat_threshold) if args.reward_mode == 'repeat'
                else structured_eval.StructuredMemoEpisode)
    if args.concise_thinking:
        return (partial(concise_eval.ConciseRepeatMemoEpisode, repeat_penalty=args.repeat_penalty,
                        repeat_threshold=args.repeat_threshold) if args.reward_mode == 'repeat'
                else concise_eval.ConciseMemoEpisode)
    if args.thinking_budget is not None:
        return (partial(budget_eval.BudgetRepeatMemoEpisode, repeat_penalty=args.repeat_penalty,
                        repeat_threshold=args.repeat_threshold) if args.reward_mode == 'repeat'
                else budget_eval.BudgetMemoEpisode)
    if args.thinking:
        return (partial(thinking_eval.ThinkingRepeatMemoEpisode, repeat_penalty=args.repeat_penalty,
                        repeat_threshold=args.repeat_threshold) if args.reward_mode == 'repeat'
                else thinking_eval.ThinkingMemoEpisode)
    normalized = args.input_protocol == PROTOCOL
    repeat_class = InputRepeatMemoEpisode if normalized else RepeatMemoEpisode
    return (partial(repeat_class,repeat_penalty=args.repeat_penalty,
                    repeat_threshold=args.repeat_threshold)
            if args.reward_mode=='repeat' else (InputMemoEpisode if normalized else MemoEpisode))


def new_episode(game_path, args, episode_id=0):
    return episode_factory(args)(game_path, episode_id, args.hint_stuck_turns, args.hint_window_turns,
                       eval_hints=True, **trainer.episode_reward_options(args))


def collect_rollout(model, head, tokenizer, generation, episode, args, log, game_path,
                    update, training_episodes, final_update=False):
    samples = []
    for index in range(args.rollout_turns):
        ended = trainer.episode_end_reason(episode,args)
        if ended:
            finished = dict(**episode.summary(),end_reason=ended)
            training_episodes.append(finished)
            log('training_episode_end',**finished)
            episode = new_episode(game_path,args,episode.episode_id+1)
        sample = trainer.collect_turn(model,head,tokenizer,generation,episode,args,log,
                                      'train',args.seed,update,training=True)
        truncated = trainer.episode_end_reason(episode,args)=='episode_limit'
        segment_cut = final_update and index==args.rollout_turns-1 and not sample['terminal'] and not truncated
        truncated = truncated or segment_cut
        sample.update(truncated=truncated,episode_id=episode.episode_id,episode_turn=episode.turn-1)
        if segment_cut:
            sample['segment_truncated']=True
        if truncated:
            sample['timeout_value']=trainer.bootstrap_value(model,head,tokenizer,episode,args)
            log('time_limit',episode_id=episode.episode_id,turns=episode.turn,
                timeout_value=sample['timeout_value'],segment_limit=segment_cut)
        samples.append(sample)
    return samples,episode


def archive_sources(root,reference):
    hashes=goal.archive_sources(root,reference)
    for name in ('src/train_escape_ppo_qwen35_9b.py','src/escape_ppo_resume.py',
                 'tests/test_escape_ppo_qwen35_9b.py','scripts/run_escape_ppo_qwen35_9b.sh',
                 'docs/PPO_QWEN35_9B.md'):
        path=goal.WORKSPACE/name
        dest=root/'source'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
        hashes[name]=goal.sha256(path)
    for name in ('src/train_escape_ppo_qwen35_9b_followup.py','src/escape_repeat_reward.py',
                 'src/escape_adaptive_thinking.py','tests/test_escape_adaptive_thinking.py',
                 'src/escape_structured_prompt.py','tests/test_escape_structured_prompt.py',
                 'src/escape_concise_thinking.py','tests/test_escape_concise_thinking.py',
                 'src/escape_budget_eval.py','tests/test_escape_budget_eval.py',
                 'src/escape_thinking_eval.py','tests/test_escape_thinking_eval.py',
                 'src/escape_input_protocol.py','tests/test_escape_input_protocol.py',
                 'src/escape_checkpoint_qwen35_9b.py','src/replay_escape_repeat_reward.py',
                 'tests/test_escape_repeat_reward.py','tests/test_escape_9b_followup.py',
                 'scripts/run_escape_ppo_qwen35_9b_followup.sh','docs/PPO_QWEN35_9B_FOLLOWUP.md'):
        path=goal.WORKSPACE/name
        dest=root/'source'/name
        dest.parent.mkdir(parents=True,exist_ok=True)
        shutil.copy2(path,dest)
        hashes[name]=goal.sha256(path)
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
        instruction=(structured_eval.structured_instruction() if args.structured_prompt else
                     concise_eval.concise_instruction() if args.concise_thinking else
                     thinking_eval.thinking_instruction() if args.thinking else
                     input_instruction() if args.input_protocol == PROTOCOL else memo_instruction()),
        input_protocol=args.input_protocol,base_instruction=runner.USER_INSTRUCTION,memo=reference['memo'],
        generation_protocol=(adaptive_eval.MODE if args.adaptive_thinking else
                             budget_eval.MODE if args.thinking_budget is not None else None),
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        source_sha256=archive_sources(root,reference),reward=new_episode(game_path,args).tracker.settings(),
        packages=runner.package_versions(),slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        gpu=None if args.check else torch.cuda.get_device_name(),thinking=args.thinking,planned_train_turns=args.updates*args.rollout_turns,
        policy_origin=dict(mode='fresh_lora_on_base_model',model=goal.MODEL_ID,revision=goal.REVISION,
                           checkpoint=None,prior_4b_adapter_loaded=False),
        comparison_reference=dict(run=str(goal.REFERENCE_RUN),manifest_sha256=goal.REFERENCE_SHA256),
        algorithm='token PPO; response-only loss; GAE across actions; frozen base reference via disable_adapter',
        evaluation='paired pre/post seeds; same game, memo and hints; no held-out generalization claim',
        reward_change=args.reward_mode!='baseline',model_verification_sha256=goal.sha256(goal.VERIFICATION))
    if args.adaptive_thinking:
        manifest.update(thinking_mode='adaptive',adaptive_reasoning=adaptive_eval.policy_settings(args.reasoning_trigger),
            instruction_by_mode={name:adaptive_eval.instruction(active) for name,active in [('off',False),('on',True)]})
    checkpoint=args.resume or args.init_policy or args.eval_checkpoint
    mode='resume' if args.resume else ('policy' if args.init_policy else 'evaluate')
    state,origin=(read_checkpoint(checkpoint,manifest,mode,args.reset_episode_on_resume)
                  if checkpoint else (None,None))
    if origin:
        manifest['policy_origin']=origin
    if args.thinking:
        comparison_reader = (adaptive_eval.read_comparison if args.adaptive_thinking else
                             structured_eval.read_comparison if args.structured_prompt else
                             concise_eval.read_comparison if args.concise_thinking else
                             budget_eval.read_comparison if args.thinking_budget is not None else thinking_eval.read_comparison)
        manifest['thinking_comparison'] = comparison_reader(manifest, origin)
        shutil.copy2(thinking_eval.REFERENCE_RUN/'manifest.json', root/'thinking_reference_manifest.json')
        if args.structured_prompt:
            shutil.copy2(structured_eval.REFERENCE_RUN/'manifest.json', root/'structured_reference_manifest.json')
        if args.concise_thinking:
            shutil.copy2(concise_eval.REFERENCE_RUN/'manifest.json', root/'concise_reference_manifest.json')
        if args.thinking_budget is not None:
            shutil.copy2(budget_eval.REFERENCE_RUN/'manifest.json', root/'budget_reference_manifest.json')
    initial_updates=origin['completed_updates'] if args.resume else 0
    initial_turns=origin['completed_train_turns'] if args.resume else 0
    manifest.update(initial_updates=initial_updates,initial_train_turns=initial_turns,
                    mode='evaluation_only' if args.eval_checkpoint else 'training',
                    planned_train_turns=0 if args.eval_checkpoint else args.updates*args.rollout_turns)
    if args.check:
        result=goal.cpu_check(reference,args,path)
        if args.input_protocol == PROTOCOL:
            tokenizer=AutoTokenizer.from_pretrained(path,local_files_only=True)
            if args.thinking_budget is not None:
                result['budget_boundary_token_ids'] = budget_eval.tokenizer_boundaries(tokenizer)
            result.update(legacy_initial_prompt_matches=result['initial_prompt_matches'],initial_prompt_matches=False)
            if args.adaptive_thinking:
                modes = adaptive_eval.cpu_inputs(new_episode(game_path,args),tokenizer,args)
                result.update(adaptive_inputs=modes,input_tokens=modes['off']['input_tokens'],
                    prompt_sha256=modes['off']['prompt_sha256'],dropped_history_turns=modes['off']['dropped_history_turns'],
                    initial_thinking=False,thinking_mode='adaptive',
                    adaptive_reasoning=manifest['adaptive_reasoning'],instruction_by_mode=manifest['instruction_by_mode'],
                    on_mode_uses_synthetic_failures_for_cpu_check=True)
            else:
                _,messages,prompt,inputs,dropped=new_episode(game_path,args).inputs(tokenizer,args)
                if not messages[0]['content'].startswith(manifest['instruction']+'\nRecent action history:'):
                    raise ValueError('실제 평가 입력과 manifest 안내가 다릅니다')
                result.update(input_tokens=inputs['input_ids'].shape[1],
                              prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),dropped_history_turns=dropped)
        result['settings']=manifest['settings']
        result.update(reward=manifest['reward'],checkpoint=origin,source_sha256=manifest['source_sha256'],
                      instruction=manifest['instruction'],input_protocol=args.input_protocol,
                      thinking=args.thinking,thinking_comparison=manifest.get('thinking_comparison'),
                      generation_protocol=manifest['generation_protocol'],
                      model_weights_loaded=False,gpu_used=False)
        (root/'preflight.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
        print(json.dumps(result,ensure_ascii=False,indent=2))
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
                evaluate = (adaptive_eval.evaluate if args.adaptive_thinking else
                            budget_eval.evaluate if args.thinking_budget is not None else trainer.evaluate)
                after=evaluate(model,head,tokenizer,generation,args,log,game_path,'checkpoint_eval',
                                       episode_factory=factory)
                reason='completed'
                return
            if not args.resume:
                before=trainer.evaluate(model,head,tokenizer,generation,args,log,game_path,'before',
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
                           trainer.bootstrap_value(model,head,tokenizer,episode,args))
                print(f'PPO update={update} started; collected={(update+1)*args.rollout_turns}',flush=True)
                std=trainer.prepare_advantages(samples,bootstrap,args)
                stats=trainer.update_policy(model,head,optimizer,samples,args,log,update)
                stats.update(update=update,advantage_std=std,bootstrap=bootstrap,
                    collected_train_turns=(update+1)*args.rollout_turns,
                    task_reward=sum(s['reward'] for s in samples),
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
            after=trainer.evaluate(model,head,tokenizer,generation,args,log,game_path,'after',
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
