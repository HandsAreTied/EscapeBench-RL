"""SFT + feature-transition GAIL with PPO, separate from fixed-reward runs."""
import argparse
from contextlib import ExitStack, contextmanager, redirect_stdout
from dataclasses import asdict
import copy
import json
import os
from pathlib import Path
import random
import signal
import time
import uuid

import torch
from torch import nn
from safetensors.torch import load_file
import train_escape_sft_ppo as sftppo
from escape_gail import GailConfig, GailEvaluator, FEATURES, FEATURE_VERSION, EXPERT_ROOT, load_experts

lifecycle, potential = sftppo.lifecycle, sftppo.potential
original, ppo, entry, base = sftppo.original, sftppo.ppo, sftppo.entry, sftppo.base
require, override = sftppo.require, sftppo.override
validate_sft, attach_policy, diagnostic = sftppo.validate_sft, sftppo.attach_policy, sftppo.diagnostic
check_adapter, adapter_state, tensor_digest = sftppo.check_adapter, sftppo.adapter_state, sftppo.tensor_digest
REFERENCE, PPO_RUN = sftppo.REFERENCE, sftppo.PPO_RUN
SHARED_SETTINGS = sftppo.SHARED_SETTINGS
PROTOCOL = 'multienv_sft_gail_ppo_v1'
CORE_ADVANTAGES = ppo.advantages
ENGINE = None


def make_engine(args):
    train, holdout, sources = load_experts(Path(args.expert_root))
    config = GailConfig(steps=args.discriminator_steps, learning_rate=args.discriminator_lr,
                        scale=args.gail_scale, seed=args.seed + 5429)
    return GailEvaluator(train, holdout, sources, config)


def parse_args(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--expert_root', type=Path, default=EXPERT_ROOT)
    parser.add_argument('--discriminator_steps', type=int, default=32)
    parser.add_argument('--discriminator_lr', type=float, default=.001)
    parser.add_argument('--gail_scale', type=float, default=.1)
    extra, rest = parser.parse_known_args(argv)
    args = sftppo.parse_args(['--log_dir', str(base.goal.LOG_ROOT/'sft_gail_ppo')]+rest)
    vars(args).update(vars(extra))
    if args.smoke:
        args.updates = 2  # Exercise two alternating discriminator/policy updates.
    GailConfig(steps=args.discriminator_steps, learning_rate=args.discriminator_lr, scale=args.gail_scale)
    return args


def consume_batch(model, head, tokenizer, generation, prepared, cfg, update, deadline, log):
    captured = []
    def capture(kind, **fields):
        if kind == 'step':
            captured.append(fields)
            fields = dict(fields, reward_role='environment_audit_not_ppo; relabeled in rollout before GAE')
        log(kind, **fields)
    samples = sftppo.consume_batch(model, head, tokenizer, generation, prepared, cfg, update, deadline, capture)
    if samples is None:
        return None
    require(len(samples) == len(captured), 'GAIL step/sample mismatch')
    for sample, event in zip(samples, captured):
        require(sample['branch_id'] == event['branch_id'] and sample['turn'] == event['turn'], 'GAIL step order mismatch')
        sample['gail_features'] = ENGINE.encode(event, sample['branch_id'], sample['episode_id'])
    return samples


def advantages(samples, bootstraps, args):
    # Discriminator training and rollout relabeling form one transaction. A signal
    # may arrive here while the inherited loop still considers its state safe.
    old_engine, old_samples = ENGINE.state_dict(), copy.deepcopy(samples)
    try:
        report = ENGINE.fit_and_score(samples)
        stats = CORE_ADVANTAGES(samples, bootstraps, args)
    except BaseException:
        ENGINE.load_state_dict(old_engine); samples[:] = old_samples
        raise
    return dict(stats, discriminator=report)


def save_training(root, model, head, optimizer, branches, manifest, runtime):
    require(ENGINE is not None, 'Missing discriminator')
    # A signal can arrive between successful relabeling and the inherited loop's
    # next statement setting phase=ready. Preserve that already-fitted boundary.
    if runtime['phase'] == 'collect' and ENGINE.last_policy_version == runtime['update']:
        require(bool(runtime['samples']) and all(s.get('gail_version') == ENGINE.version for s in runtime['samples']),
                'Incomplete GAIL boundary cannot be published')
        runtime['phase'] = 'ready'
    runtime['gail'] = ENGINE.state_dict()
    return sftppo.save_training(root, model, head, optimizer, branches, manifest, runtime)


def archive(root):
    hashes = sftppo.archive(root)
    for name in ('src/escape_gail.py', 'src/train_escape_gail.py', 'tests/test_escape_gail.py',
                 'scripts/run_escape_gail.sh', 'scripts/run_escape_gail_eval.sh', 'docs/GAIL_PPO.md'):
        src = base.WORKSPACE/name; dest = root/'source'/name
        dest.parent.mkdir(parents=True, exist_ok=True); entry.shutil.copy2(src, dest)
        hashes[name] = ppo.state_io.sha(src)
    if ENGINE is not None:
        for name, expected in ENGINE.sources.items():
            src = Path(name)
            require(ppo.state_io.sha(src) == expected, 'Expert file changed during run')
            dest = root/'expert_data'/src.name
            dest.parent.mkdir(parents=True, exist_ok=True); entry.shutil.copy2(src, dest)
    return hashes


@contextmanager
def protocol_context(engine=None):
    global ENGINE
    previous = ENGINE
    ENGINE = engine
    try:
        with sftppo.protocol_context(), ExitStack() as stack:
            for obj, name, value in [(potential, 'PROTOCOL', PROTOCOL), (ppo, 'PROTOCOL', PROTOCOL),
                    (original, 'consume_batch', consume_batch), (ppo, 'advantages', advantages),
                    (ppo, 'save_training', save_training), (potential, 'archive', archive)]:
                stack.enter_context(override(obj, name, value))
            yield
    finally:
        ENGINE = previous


def read_checkpoint(path):
    resolved = Path(path).resolve()
    if (resolved/'LATEST').exists():
        resolved /= (resolved/'LATEST').read_text().strip()
    hashes = json.loads((resolved/'integrity.json').read_text())
    required = {'adapter/adapter_model.safetensors', 'adapter/adapter_config.json',
                f'adapter/{REFERENCE}/adapter_model.safetensors', f'adapter/{REFERENCE}/adapter_config.json',
                'training.pt', 'manifest.json', 'environment/LATEST'}
    require(required.issubset(hashes), 'GAIL mandatory checkpoint files missing')
    require(all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in hashes), 'Invalid checkpoint path')
    with protocol_context():
        result = sftppo.CORE_READ(resolved)
    path, manifest, env, state = result
    require(manifest.get('method') == 'SFT+GAIL-PPO' and manifest.get('reference_policy') == 'frozen_initial_sft', 'GAIL policy origin mismatch')
    ref = load_file(str(path/f'adapter/{REFERENCE}/adapter_model.safetensors'))
    require(tensor_digest(ref) == manifest['sft_origin']['reference_tensor_sha256'], 'Frozen SFT reference changed')
    args = argparse.Namespace(**manifest['settings'])
    engine = make_engine(args)
    require(manifest['expert_sources'] == engine.sources and manifest['gail_config'] == asdict(engine.config)
            and manifest['gail_feature_version'] == FEATURE_VERSION and tuple(manifest['gail_features']) == FEATURES,
            'GAIL manifest/data mismatch')
    engine.load_state_dict(env['runtime']['gail'])
    runtime = env['runtime']
    expected = runtime['update'] + int(runtime['phase'] == 'ready')
    require(engine.version == expected and engine.last_policy_version == expected-1, 'GAIL/PPO boundary mismatch')
    for sample in runtime['samples']:
        require(len(sample['gail_features']) == len(FEATURES), 'Missing GAIL rollout features')
        if runtime['phase'] == 'ready':
            require(sample.get('gail_version') == engine.version, 'Ready rewards missing')
    return result


def validate_completion(report, args):
    """A scheduled safe stop is resumable, never a completed training run.

    Smoke still requires every planned update; unsafe/error boundaries always fail.
    """
    completed = report['reason'] == 'completed' and report['completed_updates'] == args.updates
    partial = (not args.smoke and report['reason'] in ('soft_time_limit', 'time_limit', 'interrupted')
               and report['completed_updates'] < args.updates
               and report.get('safe_boundary') and report.get('latest_checkpoint'))
    require(completed or partial, '학습 완료/안전 재개 경계가 아닙니다: '+report['reason'])
    return bool(completed)


def train_main(argv):
    args = parse_args(argv)
    if not args.check:
        require(bool(os.environ.get('SLURM_JOB_ID')) and torch.cuda.is_available() and torch.cuda.device_count() == 1,
                'GPU 학습은 Slurm 단일 GPU에서만 실행합니다')
    began = time.monotonic()
    torch.set_num_threads(2 if args.check else 4)
    torch.manual_seed(args.seed); random.seed(args.seed)
    origin = validate_sft(args.sft_checkpoint, args.lora_rank)
    baseline = json.loads((original.BASELINE/'manifest.json').read_text())
    ppo.state_io.verify_sources(baseline)
    old = json.loads((PPO_RUN/'manifest.json').read_text())
    differences = {k: [old['settings'][k], getattr(args,k)] for k in SHARED_SETTINGS if old['settings'][k] != getattr(args,k)}
    # Budget overrides are explicit and recorded; agent/prompt settings stay fixed.
    cfg = base.settings(args.episode_turns, 0)
    require(vars(cfg) == old['agent_settings'], '기존 PPO 에이전트 설정 불일치')
    require(asdict(potential.reward_config(args)) == old['reward_config'], '기존 PPO 보상 설정 불일치')
    for on in (False, True):
        require(entry.batch.plan_instruction(on) == baseline['instruction_by_mode']['on' if on else 'off'], 'Baseline 지침 불일치')
    root = args.log_dir/(base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    print('SFT+GAIL-PPO RUN_DIR='+str(root), flush=True)
    tokenizer = base.AutoTokenizer.from_pretrained(base.goal.verified_snapshot(), local_files_only=True)
    engine = make_engine(args)
    with protocol_context(engine), potential.isolated_protocol(args):
        with open(os.devnull, 'w') as sink, redirect_stdout(sink):
            branches = entry.make_branches(ppo.TRAIN_GAMES, args.train_seeds, cfg)
        manifest = dict(method='SFT+GAIL-PPO', training_protocol=PROTOCOL, model=base.goal.MODEL_ID,
            revision=base.goal.REVISION, training_updates=0, adapter_loaded=True,
            train_games=list(ppo.TRAIN_GAMES), test_game='game3-2-easy', test_game_used=False,
            policy_origin='SFT checkpoint recorded in sft_origin; new PPO optimizer and zero critic; no032',
            sft_origin=origin, reference_policy='frozen_initial_sft', planned_total_updates=args.updates,
            settings={k: str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            agent_settings=vars(cfg), reward_config=asdict(potential.reward_config(args)),
            reward_protocol='gail_logodds_escape_step_v1',
            gail_config=asdict(engine.config), gail_feature_version=FEATURE_VERSION,
            gail_features=FEATURES, expert_sources=engine.sources,
            expert_split={g:dict(train_A=len(engine.train[g]),holdout_B=len(engine.holdout[g])) for g in ppo.TRAIN_GAMES}, instruction_by_mode=baseline['instruction_by_mode'],
            baseline_run=str(original.BASELINE), compute_dtype=args.compute_dtype,
            ppo_comparator=str(PPO_RUN), settings_differences_from_ppo=differences,
            comparison_limit='SFT initialization and fixed SFT KL; potential/repeat replaced by learned transition-feature log-odds; escape/step retained; not canonical TRPO GAIL',
            source_sha256=archive(root), packages=base.runner.package_versions(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
            loss='environment_turn_GAE; token_mean_per_action; equal_action_minibatch_mean')
        (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
        if args.check:
            with open(os.devnull,'w') as sink, redirect_stdout(sink):
                modes = {str(on): [dict(game=p['branch'].game_name,tokens=len(p['ids']),thinking=p['selected'].thinking)
                         for p in entry.smoke_inputs(branches,tokenizer,cfg,on)] for on in (False,True)}
            report = dict(passed=True,gpu_used=False,model_weights_loaded=False,modes=modes,
                          source_adapter_verified=True,reference_policy='frozen_initial_sft',
                          planned_actions=args.updates*args.rounds*len(branches),settings_differences_from_ppo=differences,
                          gail_features=len(FEATURES), discriminator_parameters=sum(p.numel() for p in engine.model.parameters()),
                          expert_split=manifest['expert_split'])
            (root/'preflight.json').write_text(json.dumps(report,indent=2)); print(report,flush=True)
            return root
        with (root/'events.jsonl').open('x') as stream:
            def log(event, **fields):
                stream.write(json.dumps(dict(event=event,timestamp_kst=base.runner.now(),**fields),ensure_ascii=False,allow_nan=False)+'\n');stream.flush()
            log('start',**manifest)
            previous = signal.signal(signal.SIGTERM,lambda *a: (_ for _ in ()).throw(KeyboardInterrupt()))
            try:
                raw, mapping = potential.load_model(args.compute_dtype)
                model = attach_policy(raw,args.sft_checkpoint/'adapter',args.sft_checkpoint/'adapter')
                head = nn.Linear(model.config.hidden_size,1).to('cuda',dtype=torch.float32)
                nn.init.zeros_(head.weight); nn.init.zeros_(head.bias)
                optimizer = torch.optim.AdamW([
                    dict(params=[p for p in model.parameters() if p.requires_grad],lr=args.learning_rate),
                    dict(params=head.parameters(),lr=args.value_learning_rate)],eps=1e-5,weight_decay=0.)
                for b in branches:
                    b.generator = torch.Generator(device='cuda').manual_seed(b.generator_seed)
                generation = base.runner.make_generation_config(tokenizer,model,dict(max_new_tokens=4192,
                    do_sample=False,top_p=1.,top_k=0,num_beams=1,repetition_penalty=1.,use_cache=True))
                head.eval()
                log('model_ready',method='SFT+GAIL-PPO',device_map=mapping,devices=potential.memory_all(),
                    optimizer_state_count=len(optimizer.state),reference_tensor_sha256=tensor_digest(adapter_state(model,REFERENCE)),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
                diagnostic(model,head,tokenizer,generation,branches,cfg,began+args.hard_minutes*60,log,args)
                runtime = dict(update=0,total_turns=0,samples=[],phase='collect')
                report = original.train(model,head,optimizer,tokenizer,generation,branches,cfg,args,root,manifest,runtime,log,began)
                completed = validate_completion(report, args)
                if not completed:
                    log('resumable_stop', reason=report['reason'], completed_updates=report['completed_updates'],
                        planned_updates=args.updates, latest_checkpoint=report['latest_checkpoint'])
                    print('RESUMABLE_STOP checkpoint='+report['latest_checkpoint'], flush=True)
                if args.smoke:
                    saved, _, env, state = read_checkpoint(report['latest_checkpoint'])
                    check_adapter(model, saved/'adapter')
                    check_adapter(model, saved/'adapter'/REFERENCE, REFERENCE)
                    require(bool(state['optimizer']['state']), '진단 optimizer state가 비어 있습니다')
                    require(env['runtime']['update'] == args.updates and not env['runtime']['samples'], '진단 최종 경계 불일치')
                    require(env['runtime']['gail']['version'] == args.updates, '판별자 업데이트 누락')
                    require(bool(env['runtime']['gail']['optimizer']['state']), '판별자 optimizer 누락')
                    for name, tensor in engine.model.state_dict().items():
                        require(torch.equal(tensor, env['runtime']['gail']['model'][name]), '판별자 저장 불일치')
                    require(engine.last_report['parameter_delta_l2'] > 0, '판별자 실제 갱신 없음')
                    log('gail_ppo_smoke_passed', actor_saved_exactly=True, reference_saved_exactly=True,
                        discriminator_saved_exactly=True, discriminator_updates=engine.version,
                        checkpoint_integrity=True, actual_updates=env['runtime']['update'])
            finally:
                signal.signal(signal.SIGTERM,previous)
    return root


def resume_main(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--checkpoint', type=Path, required=True)
    known, _ = parser.parse_known_args(argv)
    path, manifest, env, state = read_checkpoint(known.checkpoint)
    engine = make_engine(argparse.Namespace(**manifest['settings']))
    engine.load_state_dict(env['runtime']['gail'])
    del env, state
    def attach(raw, rank):
        require(rank == manifest['settings']['lora_rank'], 'Resume rank mismatch')
        model = attach_policy(raw, path/'adapter', path/'adapter'/REFERENCE)
        return model, [n for n,p in model.named_parameters() if p.requires_grad]
    with protocol_context(engine), override(lifecycle, 'read_checkpoint', read_checkpoint), override(original.lora, 'attach_lora', attach):
        lifecycle.resume_main(['--log_dir', str(base.goal.LOG_ROOT/'sft_gail_ppo_resume')]+argv)


def eval_main(argv):
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument('--checkpoint', type=Path, required=True)
    known, _ = parser.parse_known_args(argv)
    read_checkpoint(known.checkpoint)
    # No discriminator, no reward learning during frozen evaluation.
    with override(ppo, 'PROTOCOL', PROTOCOL):
        lifecycle.frozen.main(['--games', 'game1-1-easy', 'game2-1-easy', 'game3-2-easy',
            '--seeds', '1601', '1602', '1603', '1604', '--turns', '2048',
            '--soft_minutes', '2865', '--hard_minutes', '2875',
            '--log_dir', str(base.goal.LOG_ROOT/'sft_gail_ppo_eval')]+argv)


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    require(argv and argv[0] in ('train', 'resume', 'eval'), 'Usage: train_escape_gail.py {train|resume|eval} [options]')
    return {'train': train_main, 'resume': resume_main, 'eval': eval_main}[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
