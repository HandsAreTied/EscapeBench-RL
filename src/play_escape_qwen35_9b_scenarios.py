"""Three-scenario frozen original 9B evaluation; no adapters or PPO updates."""
import argparse
from contextlib import contextmanager
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import shutil
import signal
import time
from types import SimpleNamespace
import uuid

import torch
from transformers import AutoTokenizer
import escape_hint_thinking as probe
import escape_rewards as rewards
import train_escape_ppo as base_trainer
import train_escape_ppo_qwen35 as trainer
import play_escape_qwen35 as runner
import play_escape_qwen35_9b_goal as goal
from escape_training_hints import TrainingHints

WORKSPACE = Path(__file__).resolve().parents[1]
SCENARIOS = {
    'game1-1-easy': ('living room', 'right door to the exit', 0, 24),
    'game2-1-easy': ('sanctum', 'pipe', 1, 22),
    'game3-2-easy': ('office room overview', 'ventilation pipe fence', 0, 28),
}


def paths(game):
    if game not in SCENARIOS:
        raise ValueError('Unsupported scenario')
    return (runner.REPO_DIR/'data'/f'{game}.yaml',
            runner.REPO_DIR/'data/reference'/f"key_log_{game[4:-5]}.txt")


@contextmanager
def scenario_context(game):
    """Route shared legacy helpers only in this single-game process scope.

    Existing files and historical runners are untouched. All bound aliases are
    restored on exit, including exceptions. Never run these globals concurrently.
    """
    scene_name, item_name, end_state, _ = SCENARIOS[game]
    _, reference = paths(game)
    def escaped(graph):
        if scene_name not in graph.scenes or item_name not in graph.scenes[scene_name].items:
            raise ValueError('Game and terminal specification do not match')
        target = graph.scenes[scene_name].items[item_name]['item']
        return target.current_state == end_state and not target.interactable
    def hints(_legacy_path, stuck_turns=50, window_turns=10):
        return TrainingHints(reference, stuck_turns, window_turns)
    replacements = [(m, 'actual_escape', escaped) for m in
                    (rewards, base_trainer, trainer, runner)]
    replacements.append((trainer, 'TrainingHints', hints))
    originals = [(m, name, getattr(m, name)) for m, name, _ in replacements]
    try:
        for m, name, value in replacements:
            setattr(m, name, value)
        yield escaped
    finally:
        for m, name, value in reversed(originals):
            setattr(m, name, value)


def settings(turns, seed):
    return SimpleNamespace(eval_turns=turns, eval_seeds=[seed], seed=seed,
        memory=10, temperature=.7, hint_stuck_turns=50, hint_window_turns=10,
        eval_hints=True, reasoning_policy='hint', on_tokens=4192,
        thinking=False, max_new_tokens=4192, context_limit=8032,
        loop_tracking=True, loop_penalty=-.02, loop_window=12,
        loop_visit_threshold=3, repeat_penalty=-.01, repeat_threshold=3,
        input_protocol='quoted_input_v1')


def archive(root, game):
    files = list((WORKSPACE/'src').glob('*.py'))
    files += list((runner.REPO_DIR/'src/env').glob('*.py'))
    files += list(paths(game))
    files += [WORKSPACE/'scripts/run_escape_qwen35_9b_scenarios.sh',
              WORKSPACE/'tests/test_escape_scenarios.py',
              WORKSPACE/'qwen35_env/pyproject.toml', WORKSPACE/'qwen35_env/uv.lock']
    hashes = {}
    for path in files:
        name = str(path.relative_to(WORKSPACE))
        dest = root/'source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, dest)
        hashes[name] = goal.sha256(path)
    return hashes


def check_inputs(tokenizer, game, args):
    result = {}
    with scenario_context(game) as escaped:
        for on in (False, True):
            ep = probe.new_episode(paths(game)[0], args)
            assert not escaped(ep.game)
            assert ep.hints.reference == TrainingHints(paths(game)[1]).reference
            if on:
                ep.hints.active = dict(reference_index=-1, text='Training hint: CPU fixture.', kind='cpu_fixture')
                ep.hints.remaining = ep.hints.window_turns
            selected = ep.select(args)
            _, _, prompt, inputs, _ = ep.inputs(tokenizer, selected)
            result['on' if on else 'off'] = dict(thinking=selected.thinking,
                input_tokens=inputs['input_ids'].shape[1], max_new_tokens=selected.max_new_tokens,
                prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest())
    return result


def evaluate(model, tokenizer, generation, args, game, log):
    if any(p.requires_grad for p in model.parameters()) or getattr(model, 'peft_config', None):
        raise ValueError('Only a frozen original model is allowed')
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    with scenario_context(game):
        result = probe.evaluate(model, tokenizer, generation, args, log, paths(game)[0])
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--game', choices=SCENARIOS, required=True)
    parser.add_argument('--seed', type=int, default=1601)
    parser.add_argument('--eval_turns', type=int, default=2048)
    parser.add_argument('--check', action='store_true')
    parser.add_argument('--log_dir', type=Path, default=goal.LOG_ROOT/'scenario_base')
    args = parser.parse_args(argv)
    if not 0 <= args.seed < 2**32 or not 1 <= args.eval_turns <= 4096:
        parser.error('Invalid seed or turn budget')
    if not args.check and (not os.environ.get('SLURM_JOB_ID') or not torch.cuda.is_available()):
        parser.error('GPU inference requires a Slurm GPU allocation; use --check for CPU')
    torch.set_num_threads(2)
    cfg = settings(args.eval_turns, args.seed)
    snapshot = goal.verified_snapshot()
    root = args.log_dir/(runner.datetime.now(runner.KST).strftime('%Y%m%d_%H%M%S')
                        +'_'+args.game+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    with scenario_context(args.game):
        reward = probe.new_episode(paths(args.game)[0], cfg).tracker.settings()
    manifest = dict(model=goal.MODEL_ID, revision=goal.REVISION, game=args.game,
        mode='evaluation_only', policy_kind='base_model', adapter_loaded=False,
        checkpoint=None, training_updates=0, settings=vars(cfg),
        instruction_by_mode={k:probe.adaptive.instruction(v) for k,v in [('off',False),('on',True)]},
        adaptive_reasoning=probe.policy_settings(cfg), reward=reward,
        reward_usage='logging_and_progress_hint_tracking_only; never fed as numeric reward to model; no updates',
        terminal_spec=dict(zip(('scene','item','state','total_key_steps'),SCENARIOS[args.game])),
        hint_reference=str(paths(args.game)[1]), source_sha256=archive(root,args.game),
        packages=runner.package_versions(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
        slurm_array_task_id=os.environ.get('SLURM_ARRAY_TASK_ID'),
        gpu=None if args.check else torch.cuda.get_device_name(),
        model_verification_sha256=goal.sha256(goal.VERIFICATION))
    (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print('Scenario base evaluation:',root,flush=True)
    tokenizer = AutoTokenizer.from_pretrained(snapshot,local_files_only=True)
    if args.check:
        result = dict(check='passed',model_weights_loaded=False,gpu_used=False,
                      inputs=check_inputs(tokenizer,args.game,cfg))
        (root/'preflight.json').write_text(json.dumps(result,indent=2))
        print(json.dumps(result),flush=True)
        return
    began=time.monotonic();reason='error';evaluations=[];last_step={}
    def stop(signum,frame):
        raise KeyboardInterrupt(f'Signal {signum}')
    previous=signal.signal(signal.SIGTERM,stop)
    with (root/'events.jsonl').open('x') as stream:
        def log(event,**fields):
            if event=='step':
                last_step.update({k:fields[k] for k in ('turn','key_steps','actual_escape','thinking')})
            if event=='evaluation':evaluations.append(fields)
            stream.write(json.dumps(dict(event=event,timestamp_kst=runner.now(),**fields),
                                    ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
        log('start',**manifest)
        try:
            model,audit=runner.load_text_model(snapshot)
            goal.freeze_base_model(model)
            generation=runner.make_generation_config(tokenizer,model,dict(
                max_new_tokens=cfg.max_new_tokens,do_sample=True,temperature=cfg.temperature,
                top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
            log('model_ready',adapter_loaded=False,optimizer_created=False,
                trainable_parameters=0,loading_info=audit)
            evaluate(model,tokenizer,generation,cfg,args.game,log)
            reason='completed'
        except KeyboardInterrupt:
            reason='interrupted';raise SystemExit(130)
        except Exception as error:
            log('error',error_type=type(error).__name__,message=str(error));raise
        finally:
            summary=dict(reason=reason,game=args.game,policy_kind='base_model',adapter_loaded=False,
                training_updates=0,evaluations=evaluations,last_step=last_step,
                elapsed_seconds=time.monotonic()-began)
            (root/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
            log('end',**summary);signal.signal(signal.SIGTERM,previous)


if __name__=='__main__':main()
