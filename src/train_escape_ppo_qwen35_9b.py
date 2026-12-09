"""원본9B + 선택 조회 메모의 작은 LoRA PPO 파일럿. GPU 제출은 사용자 담당."""

import argparse
import json
import os
from pathlib import Path
import random
import shutil
import signal
import time
import uuid

import torch
from torch import nn
from transformers import AutoTokenizer

import play_escape_qwen35_9b_goal as goal
from escape_observation_memo import MemoEpisode, memo_instruction
from escape_ppo_resume import save_checkpoint

trainer, runner = goal.trainer, goal.runner


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--smoke', action='store_true')
    parser.add_argument('--updates', type=int, default=16)
    parser.add_argument('--rollout_turns', type=int, default=32)
    parser.add_argument('--episode_turns', type=int, default=512)
    parser.add_argument('--eval_turns', type=int, default=2048)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--eval_seeds', type=int, nargs='+', default=[202])
    parser.add_argument('--learning_rate', type=float, default=1e-5)
    parser.add_argument('--log_dir', type=Path, default=goal.LOG_ROOT/'ppo')
    args = parser.parse_args(argv)
    # PPO 수학/보상은 검증된 공통 구현을 사용하며 행동 안내에 보상을 추가하지 않는다.
    fixed = dict(max_new_tokens=256, context_limit=4096, memory=10, temperature=.7,
        ppo_epochs=2, minibatch_turns=4, lora_rank=8, value_learning_rate=1e-4,
        gamma=.99, gae_lambda=.95, clip=.2, value_clip=.2, value_coef=.5,
        kl_coef=.01, target_kl=.02, max_grad_norm=1., hint_stuck_turns=50,
        hint_window_turns=10, eval_hints=True, loop_tracking=True, loop_penalty=-.02,
        loop_window=12, loop_visit_threshold=3, segment_reset_end=True)
    for key, value in fixed.items():
        setattr(args, key, value)
    if args.smoke:
        args.updates, args.rollout_turns, args.episode_turns = 1, 8, 4
        args.eval_turns, args.eval_seeds = 8, [101]
        args.hint_stuck_turns, args.hint_window_turns = 1, 1
    if not all(0 < getattr(args, key) <= limit for key, limit in
               (('updates',64),('rollout_turns',64),('episode_turns',2048),('eval_turns',2048))):
        parser.error('파일럿 범위: updates1~64/rollout1~64/episode와eval1~2048')
    if not 0 < args.learning_rate <= 1e-4 or any(not 0 <= s < 2**32 for s in [args.seed,*args.eval_seeds]):
        parser.error('학습률/seed 범위를 확인하세요')
    if not args.check and not os.environ.get('SLURM_JOB_ID'):
        parser.error('GPU 학습은 Slurm 할당에서만 실행합니다. CPU 점검은 --check')
    return args


def new_episode(game_path, args, episode_id=0):
    return MemoEpisode(game_path, episode_id, args.hint_stuck_turns, args.hint_window_turns,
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
    return hashes


def main(argv=None):
    args=parse_args(argv)
    reference=goal.read_reference()
    path=goal.verified_snapshot()
    if args.check:
        result=goal.cpu_check(reference,args,path)
        # Path는 JSON 문자열로 기록한다. 모델 가중치는 로드하지 않는다.
        result['settings']={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
        result.update(planned_train_turns=args.updates*args.rollout_turns,ppo_updates=args.updates,
                      gpu_training_verified=False)
        print(json.dumps(result,ensure_ascii=False,indent=2))
        return
    if not torch.cuda.is_available():
        raise RuntimeError('Slurm GPU를 찾을 수 없습니다')
    torch.set_num_threads(2)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    game_path=runner.REPO_DIR/'data/game1-1-easy.yaml'
    root=args.log_dir/(runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True,exist_ok=False)
    manifest=dict(model=goal.MODEL_ID,revision=goal.REVISION,game='game1-1-easy',
        instruction=memo_instruction(),base_instruction=runner.USER_INSTRUCTION,memo=reference['memo'],
        settings={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
        source_sha256=archive_sources(root,reference),reward=new_episode(game_path,args).tracker.settings(),
        packages=runner.package_versions(),slurm_job_id=os.environ['SLURM_JOB_ID'],
        gpu=torch.cuda.get_device_name(),thinking=False,planned_train_turns=args.updates*args.rollout_turns,
        policy_origin=dict(mode='fresh_lora_on_base_model',model=goal.MODEL_ID,revision=goal.REVISION,
                           checkpoint=None,prior_4b_adapter_loaded=False),
        comparison_reference=dict(run=str(goal.REFERENCE_RUN),manifest_sha256=goal.REFERENCE_SHA256),
        algorithm='token PPO; response-only loss; GAE across actions; frozen base reference via disable_adapter',
        evaluation='paired pre/post seeds; same game, memo and hints; no held-out generalization claim',
        reward_change=False,model_verification_sha256=goal.sha256(goal.VERIFICATION))
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('9B PPO run:',root,flush=True)
    began=time.monotonic()
    before,after,updates,training_episodes=[],[],[],[]
    completed_turns,completed_updates,reason=0,0,'error'
    def stop(signum,frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    previous_handler=signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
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
            generation=runner.make_generation_config(tokenizer,base,dict(
                max_new_tokens=args.max_new_tokens,do_sample=True,temperature=args.temperature,
                top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
            log('model_ready',model=goal.MODEL_ID,revision=goal.REVISION,loading_info=audit,
                lora_targets=targets,trainable_parameters=sum(p.numel() for p in parameters),
                generation=generation.to_dict(),value_head_zero=True,optimizer_state_count=len(optimizer.state))
            before=trainer.evaluate(model,head,tokenizer,generation,args,log,game_path,'before',
                                    episode_factory=MemoEpisode)
            torch.manual_seed(args.seed)
            random.seed(args.seed)
            episode=new_episode(game_path,args)
            for update in range(args.updates):
                samples,episode=collect_rollout(model,head,tokenizer,generation,episode,args,log,
                    game_path,update,training_episodes,final_update=update==args.updates-1)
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
                                   episode_factory=MemoEpisode)
            reason='completed'
        except KeyboardInterrupt:
            reason='interrupted'
            raise SystemExit(130)
        except Exception as error:
            log('error',error_type=type(error).__name__,message=str(error))
            raise
        finally:
            summary=dict(reason=reason,model=goal.MODEL_ID,revision=goal.REVISION,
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
