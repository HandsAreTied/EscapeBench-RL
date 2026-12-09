"""SFT+PPO: SFT 초기 정책과 고정 참조를 분리하고 기존 PPO 수집/갱신을 재사용한다."""
import argparse
from contextlib import contextmanager, redirect_stdout, ExitStack
from dataclasses import asdict
import copy
import hashlib
import json
import os
from pathlib import Path
import random
import signal
import time
import uuid

import torch
from torch import nn
from peft import PeftModel, get_peft_model_state_dict
from safetensors.torch import load_file

import manage_escape_ppo_potential as lifecycle
import train_escape_expert_sft as sft

potential = lifecycle.potential
original, ppo, entry, base = potential.original, potential.ppo, potential.entry, potential.base
PROTOCOL = 'multienv_sft_ppo_v1'
REFERENCE = 'sft_reference'
SFT_CHECKPOINT = base.goal.LOG_ROOT/'expert_sft/20261203_171745_ace61750/checkpoint_0066'
PPO_RUN = base.goal.LOG_ROOT/'ppo_potential_multienv/20261202_212515_38b518a6'
CORE_READ = lifecycle.read_checkpoint
CORE_SAVE = ppo.save_training
CORE_ARCHIVE = potential.archive
SHARED_SETTINGS = ('updates', 'rounds', 'train_seeds', 'seed', 'episode_turns', 'lora_rank',
                   'learning_rate', 'value_learning_rate', 'gamma', 'gae_lambda', 'kl_coef',
                   'target_kl', 'clip', 'value_clip', 'value_coef', 'max_grad_norm',
                   'ppo_epochs', 'minibatch_turns', 'compute_dtype', 'max_batch_size',
                   'potential_scale', 'step_cost', 'repeat_cost')


def require(ok, message):
    if not ok:
        raise ValueError(message)


@contextmanager
def override(owner, name, value):
    old = getattr(owner, name)
    setattr(owner, name, value)
    try:
        yield
    finally:
        setattr(owner, name, old)


def tensor_digest(state):
    """어댑터 이름/저장 헤더와 무관한 텐서 값의 식별자."""
    h = hashlib.sha256()
    for key, value in sorted(state.items()):
        value = value.detach().cpu().contiguous()
        h.update(key.encode())
        h.update(str((tuple(value.shape), value.dtype)).encode())
        h.update(value.view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def adapter_state(model, name='default'):
    return get_peft_model_state_dict(model, adapter_name=name)


def check_adapter(model, path, name='default'):
    expected = load_file(str(Path(path)/'adapter_model.safetensors'))
    actual = adapter_state(model, name)
    require(set(actual) == set(expected), f'{name}: adapter 키 불일치')
    for key in expected:
        require(torch.equal(actual[key].detach().cpu(), expected[key]), f'{name}: adapter 값 불일치 {key}')


def validate_sft(path, rank):
    path = Path(path).resolve()
    sft.validate_checkpoint(path)
    manifest = json.loads((path/'manifest.json').read_text())
    config = manifest['config']
    baseline = json.loads((original.BASELINE/'manifest.json').read_text())
    progress = json.loads((path/'progress.json').read_text())
    require(config['protocol'] == sft.PROTOCOL, 'SFT 프로토콜 불일치')
    require(config['train_games'] == list(ppo.TRAIN_GAMES) and config['test_used'] is False,
            'SFT 학습 환경/Test 제외 불일치')
    require(Path(config['original_base']).resolve() == base.goal.verified_snapshot().resolve(), 'SFT 원본 모델/revision 불일치')
    require(config['lora_rank'] == rank and config['dtype'] == 'float32', 'SFT rank/dtype 불일치')
    require(progress['cursor'] == progress['total'] == config['samples'] and progress['updates'] > 0,
            '완료된 SFT 체크포인트가 필요합니다')
    require(manifest['instruction_by_mode'] == baseline['instruction_by_mode'], 'SFT/Baseline 지침 불일치')
    ac = json.loads((path/'adapter/adapter_config.json').read_text())
    require(ac['r'] == rank and ac['lora_dropout'] == 0 and ac['bias'] == 'none', 'SFT adapter 설정 불일치')
    # 9B 가중치를 할당하지 않고 실제 모델 구조와 SFT 텐서 이름/shape를 대조한다.
    model_config = base.runner.Qwen3_5Config.from_pretrained(base.goal.verified_snapshot(), local_files_only=True).text_config
    with torch.device('meta'):
        skeleton, targets = original.lora.attach_lora(base.runner.Qwen3_5ForCausalLM(model_config), rank)
    expected = adapter_state(skeleton)
    actual = load_file(str(path/'adapter/adapter_model.safetensors'))
    require(set(expected) == set(actual), '실제9B SFT adapter 키 불일치')
    require(all(expected[k].shape == actual[k].shape for k in expected), '실제9B SFT adapter shape 불일치')
    del skeleton, expected
    return dict(lora_target_modules=len(targets), checkpoint=str(path), integrity_sha256=ppo.state_io.sha(path/'integrity.json'),
                adapter_sha256=ppo.state_io.sha(path/'adapter/adapter_model.safetensors'),
                reference_tensor_sha256=tensor_digest(load_file(str(path/'adapter/adapter_model.safetensors'))),
                sft_updates=progress['updates'], sft_samples=progress['cursor'])


def attach_policy(raw, actor_path, reference_path):
    """하나의 동결 원본에 학습 actor와 고정 SFT adapter를 별도로 로딩한다."""
    model = PeftModel.from_pretrained(raw, str(actor_path), adapter_name='default', is_trainable=True)
    model.load_adapter(str(reference_path), adapter_name=REFERENCE, is_trainable=False)
    model.set_adapter('default')
    for name, param in model.named_parameters():
        param.requires_grad_('lora_' in name and '.default.' in name)
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant': False})
    model.enable_input_require_grads()
    require(any(p.requires_grad for p in model.parameters()), '학습 파라미터 없음')
    require(not any(isinstance(m, nn.Dropout) and m.p != 0 for m in model.modules()), 'dropout은 0이어야 합니다')
    check_adapter(model, actor_path)
    check_adapter(model, reference_path, REFERENCE)
    return model.eval()


@contextmanager
def reference_policy(model):
    """PEFT set_adapter의 requires_grad 부수효과를 복원하고 참조에서 gradient를 차단한다."""
    require(model.active_adapter == 'default', '수집은 actor adapter에서 시작해야 합니다')
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    try:
        model.set_adapter(REFERENCE)
        for p in model.parameters():
            p.requires_grad_(False)
        with torch.no_grad():
            yield
    finally:
        model.set_adapter('default')
        for name, p in model.named_parameters():
            p.requires_grad_(flags[name])


def consume_batch(model, head, tokenizer, generation, prepared, cfg, update, deadline, log):
    # 기존 수집과 동일하며 reference forward만 원본(disable_adapter)에서 고정 SFT로 바꾼다.
    responses = entry.try_generate(model, tokenizer, generation, prepared, deadline)
    if responses is None:
        return None
    device = next(model.parameters()).device
    pending = []
    for p, (decoded, response) in zip(prepared, responses):
        ids = torch.tensor([p['ids']+response], device=device)
        with torch.no_grad():
            old, value = ppo.policy_stats(model, head, ids, len(response))
            with reference_policy(model):
                ref, _ = ppo.policy_stats(model, head, ids, len(response), with_value=False)
        require(torch.isfinite(old).all() and torch.isfinite(ref).all() and torch.isfinite(value),
                '수집 확률/가치가 유한하지 않습니다')
        pending.append((p, decoded, response, dict(input_ids=ids.cpu(), old_log_probs=old.cpu(),
                        ref_log_probs=ref.cpu(), old_value=float(value))))
    samples = []
    for p, decoded, response, stats in pending:
        b = p['branch']
        event = b.commit(p, decoded, response, 0., lambda kind, **kw: log(kind, policy_version=update, **kw))
        terminal = event['actual_escape']
        truncated = b.episode.turn >= cfg.eval_turns and not terminal
        sample = dict(**stats, game=b.game_name, branch_id=b.id, episode_id=b.episode.episode_id,
                      turn=event['turn'], reward=event['reward'], reward_components=event['reward_components'],
                      terminal=terminal, truncated=truncated, thinking=event['thinking'],
                      generation_truncated=event['generation_truncated'], policy_version=update)
        if truncated:
            sample['timeout_value'] = ppo.input_value(model, head, b.prepare(tokenizer, cfg)['ids'])
        samples.append(sample)
    return samples


def diagnostic(model, head, tokenizer, generation, branches, cfg, deadline, log, args):
    entry.gpu_smoke(model, tokenizer, generation, branches, cfg, deadline, log)
    clone = copy.deepcopy(branches[0])
    clone.generator = torch.Generator(device='cuda').manual_seed(99)
    clone.episode.hints.active = dict(reference_index=0, text='diagnostic', kind='diagnostic')
    clone.episode.hints.remaining = 10
    prepared = clone.prepare(tokenizer, cfg)
    decoded, response = entry.batch.generate_batch(model, tokenizer, generation, [prepared], deadline=deadline)[0]
    ids = torch.tensor([prepared['ids']+response], device='cuda')
    with torch.no_grad():
        old, value = ppo.policy_stats(model, head, ids, len(response))
        with reference_policy(model):
            ref, _ = ppo.policy_stats(model, head, ids, len(response), with_value=False)
    require(float((old-ref).abs().max()) < 1e-5, '초기 actor/SFT reference 확률 불일치')
    model.train()
    new, v = ppo.policy_stats(model, head, ids, len(response))
    mismatch = float((old-new.detach()).abs().max())
    require(mismatch <= .02, '수집/학습 확률 불일치')
    sample = dict(old_log_probs=old, old_value=float(value), advantage=1., **{'return': float(value)+.1})
    loss, _ = ppo.loss_for_turn(new, v, sample, args)
    loss.backward()
    require(all(p.grad is None for n, p in model.named_parameters() if f'.{REFERENCE}.' in n), '참조 gradient 발생')
    norm = torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad]+list(head.parameters()),
                                         1., error_if_nonfinite=True)
    model.zero_grad(set_to_none=True); head.zero_grad(set_to_none=True); model.eval()
    log('thinking_gradient_smoke', synthetic_hint=True, environment_actions=0, optimizer_steps=0,
        thinking=prepared['selected'].thinking, response_tokens=len(response),
        max_new_tokens=prepared['selected'].max_new_tokens, recompute_max_logprob_error=mismatch,
        initial_reference_error=float((old-ref).abs().max()), grad_norm=float(norm))


def save_training(root, model, head, optimizer, branches, manifest, runtime):
    require(model.active_adapter == 'default', '참조 활성 상태 저장 금지')
    require(tensor_digest(adapter_state(model, REFERENCE)) == manifest['sft_origin']['reference_tensor_sha256'],
            '고정 SFT reference가 변경됐습니다')
    return CORE_SAVE(root, model, head, optimizer, branches, manifest, runtime)


def archive(root):
    hashes = CORE_ARCHIVE(root)
    for name in ('src/train_escape_sft_ppo.py', 'tests/test_escape_sft_ppo.py',
                 'scripts/run_escape_sft_ppo.sh', 'scripts/run_escape_sft_ppo_eval.sh',
                 'docs/SFT_PPO.md'):
        path = base.WORKSPACE/name
        dest = root/'source'/name
        dest.parent.mkdir(parents=True, exist_ok=True)
        entry.shutil.copy2(path, dest)
        hashes[name] = ppo.state_io.sha(path)
    return hashes


@contextmanager
def protocol_context():
    # 기존 소스 파일은 보존하고 현재 프로세스의 연결만 일시적으로 교체한다.
    with ExitStack() as stack:
        for obj, name, value in [(potential, 'PROTOCOL', PROTOCOL), (ppo, 'PROTOCOL', PROTOCOL),
                                  (original, 'consume_batch', consume_batch),
                                  (original, 'diagnostic', diagnostic), (ppo, 'save_training', save_training),
                                  (potential, 'archive', archive)]:
            stack.enter_context(override(obj, name, value))
        yield


def read_checkpoint(path):
    resolved = Path(path).resolve()
    if (resolved/'LATEST').exists():
        resolved /= (resolved/'LATEST').read_text().strip()
    hashes = json.loads((resolved/'integrity.json').read_text())
    required = {'adapter/adapter_model.safetensors', 'adapter/adapter_config.json',
                f'adapter/{REFERENCE}/adapter_model.safetensors', f'adapter/{REFERENCE}/adapter_config.json',
                'training.pt', 'manifest.json', 'environment/LATEST'}
    require(required.issubset(hashes), 'SFT+PPO 필수 파일 누락')
    require(all(not Path(n).is_absolute() and '..' not in Path(n).parts for n in hashes), '잘못된 체크포인트 경로')
    with protocol_context():
        result = CORE_READ(resolved)
    path, manifest, env, state = result
    require(manifest.get('method') == 'SFT+PPO' and manifest.get('reference_policy') == 'frozen_initial_sft',
            'SFT+PPO 정책/참조 출처 불일치')
    ref = load_file(str(path/f'adapter/{REFERENCE}/adapter_model.safetensors'))
    actor = load_file(str(path/'adapter/adapter_model.safetensors'))
    require(tensor_digest(ref) == manifest['sft_origin']['reference_tensor_sha256'], '고정 reference 해시 불일치')
    require(set(actor) == set(ref) and all(actor[k].shape == ref[k].shape for k in actor), 'actor/reference 구조 불일치')
    return result


def parse_args(argv):
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument('--sft_checkpoint', type=Path, default=SFT_CHECKPOINT)
    extra, rest = parser.parse_known_args(argv)
    defaults = ['--updates','64','--rounds','32','--train_seeds','2701','2702','2703','2704',
                '--max_batch_size','8','--episode_turns','2048','--soft_minutes','2865',
                '--hard_minutes','2875','--diagnostic','--log_dir',str(base.goal.LOG_ROOT/'sft_ppo')]
    args = potential.parse_args(defaults+rest)
    if args.smoke:
        # 환경별 1행동은 초기 V=0/동일 비용일 때 advantage 분산이 0이 된다.
        # 보상·정규화·갱신 검사는 유지하고 실제 연속 행동을 충분히 수집한다.
        args.rounds = 8
    require(not args.single_trajectory, 'SFT+PPO는 두 Train 환경을 함께 사용합니다')
    require(args.compute_dtype == 'float32', '기존 PPO와 같은 FP32를 사용합니다')
    args.sft_checkpoint = extra.sft_checkpoint.resolve()
    return args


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
    require(args.smoke or not differences, 'PPO2448과 학습 설정이 다릅니다: '+str(differences))
    cfg = base.settings(args.episode_turns, 0)
    require(vars(cfg) == old['agent_settings'], '기존 PPO 에이전트 설정 불일치')
    require(asdict(potential.reward_config(args)) == old['reward_config'], '기존 PPO 보상 설정 불일치')
    for on in (False, True):
        require(entry.batch.plan_instruction(on) == baseline['instruction_by_mode']['on' if on else 'off'], 'Baseline 지침 불일치')
    root = args.log_dir/(base.runner.datetime.now(base.runner.KST).strftime('%Y%m%d_%H%M%S')+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True)
    print('SFT+PPO RUN_DIR='+str(root), flush=True)
    tokenizer = base.AutoTokenizer.from_pretrained(base.goal.verified_snapshot(), local_files_only=True)
    with protocol_context(), potential.isolated_protocol(args):
        with open(os.devnull, 'w') as sink, redirect_stdout(sink):
            branches = entry.make_branches(ppo.TRAIN_GAMES, args.train_seeds, cfg)
        manifest = dict(method='SFT+PPO', training_protocol=PROTOCOL, model=base.goal.MODEL_ID,
            revision=base.goal.REVISION, training_updates=0, adapter_loaded=True,
            train_games=list(ppo.TRAIN_GAMES), test_game='game3-2-easy', test_game_used=False,
            policy_origin='SFT checkpoint recorded in sft_origin; new PPO optimizer and zero critic; no032',
            sft_origin=origin, reference_policy='frozen_initial_sft', planned_total_updates=args.updates,
            settings={k: str(v) if isinstance(v,Path) else v for k,v in vars(args).items()},
            agent_settings=vars(cfg), reward_config=asdict(potential.reward_config(args)),
            reward_protocol='escape_potential_step_repeat_v1', instruction_by_mode=baseline['instruction_by_mode'],
            baseline_run=str(original.BASELINE), compute_dtype=args.compute_dtype,
            ppo_comparator=str(PPO_RUN), settings_differences_from_ppo=differences,
            comparison_limit='starting actor AND fixed KL reference are SFT instead of original; no reward/prompt change',
            source_sha256=archive(root), packages=base.runner.package_versions(), slurm_job_id=os.environ.get('SLURM_JOB_ID'),
            loss='environment_turn_GAE; token_mean_per_action; equal_action_minibatch_mean')
        (root/'manifest.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
        if args.check:
            with open(os.devnull,'w') as sink, redirect_stdout(sink):
                modes = {str(on): [dict(game=p['branch'].game_name,tokens=len(p['ids']),thinking=p['selected'].thinking)
                         for p in entry.smoke_inputs(branches,tokenizer,cfg,on)] for on in (False,True)}
            report = dict(passed=True,gpu_used=False,model_weights_loaded=False,modes=modes,
                          source_adapter_verified=True,reference_policy='frozen_initial_sft',
                          planned_actions=args.updates*args.rounds*len(branches),settings_differences_from_ppo=differences)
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
                log('model_ready',method='SFT+PPO',device_map=mapping,devices=potential.memory_all(),
                    optimizer_state_count=len(optimizer.state),reference_tensor_sha256=tensor_digest(adapter_state(model,REFERENCE)),
                    trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad))
                diagnostic(model,head,tokenizer,generation,branches,cfg,began+args.hard_minutes*60,log,args)
                runtime = dict(update=0,total_turns=0,samples=[],phase='collect')
                report = original.train(model,head,optimizer,tokenizer,generation,branches,cfg,args,root,manifest,runtime,log,began)
                require(report['reason']=='completed' and report['completed_updates']==args.updates,
                        '학습 예산 미완료: '+report['reason']+'; 마지막 안전 체크포인트에서 resume 가능')
                if args.smoke:
                    saved, _, env, state = read_checkpoint(report['latest_checkpoint'])
                    check_adapter(model, saved/'adapter')
                    check_adapter(model, saved/'adapter'/REFERENCE, REFERENCE)
                    require(bool(state['optimizer']['state']), '진단 optimizer state가 비어 있습니다')
                    require(env['runtime']['update'] == 1 and not env['runtime']['samples'], '진단 최종 경계 불일치')
                    log('sft_ppo_smoke_passed', actor_saved_exactly=True, reference_saved_exactly=True,
                        checkpoint_integrity=True, actual_updates=env['runtime']['update'])
            finally:
                signal.signal(signal.SIGTERM,previous)
    return root


def resume_main(argv):
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--checkpoint',type=Path,required=True)
    known,_ = parser.parse_known_args(argv)
    path, manifest, env, state = read_checkpoint(known.checkpoint)
    del env, state
    def attach(raw, rank):
        require(rank == manifest['settings']['lora_rank'], '재개 LoRA rank 불일치')
        model = attach_policy(raw,path/'adapter',path/'adapter'/REFERENCE)
        return model, [n for n,p in model.named_parameters() if p.requires_grad]
    # 기존 안전 경계/RNG/optimizer/환경 복원 루프를 그대로 사용한다.
    with protocol_context(), override(lifecycle,'read_checkpoint',read_checkpoint), override(original.lora,'attach_lora',attach):
        lifecycle.resume_main(['--log_dir',str(base.goal.LOG_ROOT/'sft_ppo_resume')]+argv)


def eval_main(argv):
    parser = argparse.ArgumentParser(add_help=False,allow_abbrev=False)
    parser.add_argument('--checkpoint',type=Path,required=True)
    known,_ = parser.parse_known_args(argv)
    read_checkpoint(known.checkpoint)
    # 평가에는 학습 패치나 reference adapter를 사용하지 않고 최종 actor만 동결한다.
    with override(ppo,'PROTOCOL',PROTOCOL):
        lifecycle.frozen.main(['--games','game1-1-easy','game2-1-easy','game3-2-easy',
                              '--seeds','1601','1602','1603','1604','--turns','2048',
                              '--soft_minutes','2865','--hard_minutes','2875',
                              '--log_dir',str(base.goal.LOG_ROOT/'sft_ppo_eval')]+argv)


def main(argv=None):
    import sys
    argv = list(sys.argv[1:] if argv is None else argv)
    require(argv and argv[0] in ('train','resume','eval'), '사용법: train_escape_sft_ppo.py {train|resume|eval} [옵션]')
    return {'train':train_main,'resume':resume_main,'eval':eval_main}[argv[0]](argv[1:])


if __name__ == '__main__':
    main()
