"""Frozen EscapeBench evaluation using only a local base model and optional Actor bundle."""
import argparse
from datetime import datetime, timezone
from importlib import metadata
import json
import math
import os
from pathlib import Path
import signal
import sys
import time
import uuid

from escape_eval_bundle import (ROOT, PROFILE, profile, require, read_bundle,
                               check_local_model, check_tokenizer, check_environment, sha256)


def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    choice = parser.add_mutually_exclusive_group(required=True)
    choice.add_argument('--bundle', type=Path)
    choice.add_argument('--baseline', action='store_true')
    parser.add_argument('--base_model_path', type=Path, required=True)
    parser.add_argument('--output_dir', type=Path, required=True)
    parser.add_argument('--games', nargs='+')
    parser.add_argument('--seeds', nargs='+', type=int)
    parser.add_argument('--turns', type=int)
    parser.add_argument('--soft_minutes', type=float)
    parser.add_argument('--hard_minutes', type=float)
    parser.add_argument('--check', action='store_true')
    args = parser.parse_args(argv)
    expected = profile()
    overrides = {}
    for key in ('games', 'seeds', 'turns', 'soft_minutes', 'hard_minutes'):
        value = getattr(args, key)
        if value is None:
            setattr(args, key, expected[key])
        else:
            overrides[key] = value
    require(args.games and set(args.games).issubset(expected['games']) and len(set(args.games)) == len(args.games), 'Invalid or duplicate games')
    require(args.seeds and len(set(args.seeds)) == len(args.seeds) and all(0 <= seed < 2**32 for seed in args.seeds), 'Invalid or duplicate seeds')
    require(1 <= args.turns <= 2048, 'turns must be between 1 and 2048')
    require(all(math.isfinite(v) for v in (args.soft_minutes, args.hard_minutes)) and 0 < args.soft_minutes < args.hard_minutes, 'Require 0 < soft_minutes < hard_minutes')
    return args, expected, overrides


def versions():
    result = {'python': sys.version.split()[0]}
    for name in ('torch', 'transformers', 'peft', 'accelerate', 'safetensors', 'tokenizers', 'huggingface-hub', 'PyYAML', 'numpy'):
        try:
            result[name] = metadata.version(name)
        except metadata.PackageNotFoundError:
            result[name] = None
    return result


def runtime(expected):
    """Reuse environment/generation helpers, without invoking a legacy entry point or checkpoint reader."""
    engine = check_environment(expected)
    sys.path.insert(0, str(engine / 'src'))
    import play_escape_qwen35_9b_batch_scenarios as entry
    # This alias only locates versioned environment assets, never historical runs.
    entry.base.runner.REPO_DIR = engine
    require(list(entry.GAMES) == expected['games'], 'Runtime scenario list differs from report')
    for on in (False, True):
        require(entry.batch.plan_instruction(on) == expected['instruction_by_mode']['on' if on else 'off'], 'Runtime Prompt differs from stored evaluation Prompt')
    require(entry.batch.PLAN_MAX_CHARS == expected['plan_max_chars'], 'Plan length mismatch')
    require(entry.base.probe.INPUT_TOKENS == expected['input_tokens'] and entry.base.probe.OFF_TOKENS == expected['off_tokens'], 'Input/output budget mismatch')
    return entry


def preflight(args, expected):
    bundle = None if args.baseline else read_bundle(args.bundle, expected)
    identity = check_local_model(args.base_model_path, expected)
    from transformers import AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(identity['path'], local_files_only=True)
    tokenizer_check = check_tokenizer(tokenizer, expected)
    entry = runtime(expected)
    cfg = entry.base.settings(args.turns, 0)
    defaults = dict(expected['settings'], eval_turns=args.turns)
    require(vars(cfg) == defaults, 'Runtime agent settings conflict with report profile')
    branches = entry.make_branches(args.games, args.seeds, cfg)
    probes = {}
    for on in (False, True):
        rows = entry.smoke_inputs(branches, tokenizer, cfg, on)
        probes['on' if on else 'off'] = [dict(game=p['branch'].game_name, input_tokens=len(p['ids']),
            prompt_sha256=__import__('hashlib').sha256(p['prompt'].encode()).hexdigest(),
            input_token_ids=p['ids'], max_new_tokens=p['selected'].max_new_tokens,
            thinking=p['selected'].thinking) for p in rows]
    return entry, cfg, branches, tokenizer, bundle, identity, tokenizer_check, probes


def load_actor(entry, path, bundle):
    """Evaluation-only load. No optimizer, critic, discriminator or environment checkpoint."""
    import torch
    from peft import PeftModel, get_peft_model_state_dict
    from safetensors.torch import load_file
    model, base_audit = entry.base.runner.load_text_model(path)
    model.float()
    adapter_audit = None
    if bundle:
        model = PeftModel.from_pretrained(model, bundle['adapter'], adapter_name='default', is_trainable=False)
        model.set_adapter('default')
        wanted = {}
        for file in bundle['weights']:
            wanted.update(load_file(file, device='cpu'))
        actual = get_peft_model_state_dict(model, adapter_name='default')
        require(set(actual) == set(wanted), 'Loaded Adapter keys are missing or unexpected')
        require(all(actual[k].shape == wanted[k].shape and torch.equal(actual[k].detach().cpu(), wanted[k]) for k in wanted), 'Loaded Adapter tensor mismatch')
        adapter_audit = dict(active_adapter='default', tensor_count=len(actual), exact_tensors_match=True,
                             loaded_adapters=list(model.peft_config))
        require(list(model.peft_config) == ['default'], 'Unexpected reference adapter loaded')
    model.requires_grad_(False)
    model.eval()
    return model, dict(base=base_audit, adapter=adapter_audit, dtype='float32', frozen=True)


def evaluate(entry, model, tokenizer, branches, cfg, args, began, log):
    import torch
    for branch in branches:
        branch.generator = torch.Generator(device='cuda').manual_seed(branch.generator_seed)
    generation = entry.base.runner.make_generation_config(tokenizer, model, dict(
        max_new_tokens=4192, do_sample=False, top_p=1., top_k=0, num_beams=1,
        repetition_penalty=1., use_cache=True))
    log('generation_config', config=generation.to_dict(), sampling='IndependentSampler_temperature0.7',
        branch_generator_seeds={b.id: b.generator_seed for b in branches})
    reason = 'error'
    tokens = 0
    generation_seconds = 0.
    sizing = entry.BatchSizing(maximum=min(12, len(branches)))
    deadline = began + args.hard_minutes * 60
    def stop(signum, frame):
        raise KeyboardInterrupt()
    previous = signal.signal(signal.SIGTERM, stop)
    error = None
    try:
        entry.gpu_smoke(model, tokenizer, generation, branches, cfg, deadline, log)
        while not all(b.finished(args.turns) for b in branches):
            for thinking, pending in entry.prepare_round(branches, tokenizer, cfg, args.turns).items():
                while pending:
                    if time.monotonic() - began >= args.soft_minutes * 60:
                        raise TimeoutError()
                    selected = pending[:sizing.caps[thinking]]
                    tick = time.monotonic()
                    torch.cuda.reset_peak_memory_stats()
                    responses = entry.try_generate(model, tokenizer, generation, selected, deadline)
                    if responses is None:
                        sizing.oom(thinking, len(selected))
                        torch.cuda.empty_cache()
                        continue
                    elapsed = time.monotonic() - tick
                    generation_seconds += elapsed
                    for prepared, (decoded, response) in zip(selected, responses):
                        prepared['branch'].commit(prepared, decoded, response, elapsed, log)
                        tokens += len(response)
                    del pending[:len(selected)]
                    sizing.observe(thinking, len(selected), entry.memory_stats())
                    print({b.id: b.episode.turn for b in branches}, flush=True)
        reason = 'completed'
    except entry.batch.GenerationDeadline:
        reason = 'generation_time_limit'
    except TimeoutError:
        reason = 'soft_time_limit'
    except KeyboardInterrupt:
        reason = 'interrupted'
    except Exception as caught:
        error = caught
        log('error', error_type=type(caught).__name__, message=str(caught))
    finally:
        signal.signal(signal.SIGTERM, previous)
    summary = entry.summary(branches, args, reason, time.monotonic()-began, tokens, generation_seconds)
    return summary, error


def main(argv=None):
    began = time.monotonic()
    args, expected, overrides = parse_args(argv)
    import torch
    torch.set_num_threads(2 if args.check else 4)
    if not args.check:
        require(torch.cuda.is_available(), 'CUDA is required for inference; use --check for CPU preflight')
    entry, cfg, branches, tokenizer, bundle, identity, tokenizer_check, probes = preflight(args, expected)
    root = args.output_dir.resolve() / (datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S') + '_' + uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    manifest = dict(schema='escape_portable_evaluation_v1', model=expected['model'], revision=expected['revision'],
        revision_verification=identity, base_model_path=identity['path'], bundle=None if bundle is None else bundle['directory'],
        adapter=None if bundle is None else bundle['adapter'], method='Baseline' if bundle is None else bundle['method'],
        policy_kind='base_model' if bundle is None else 'frozen_expert_sft_lora' if bundle['method']=='SFT' else 'frozen_new_ppo_lora',
        training_updates=0, games=args.games, seeds=args.seeds, turns=args.turns,
        settings=vars(cfg), instruction_by_mode=expected['instruction_by_mode'],
        overrides=overrides, profile_sha256=sha256(PROFILE), packages=versions(), tokenizer_check=tokenizer_check,
        soft_minutes=args.soft_minutes, hard_minutes=args.hard_minutes, check_only=args.check,
        sampling='temperature0.7_independent_sha256_game_seed_generators',
        generation_limits=dict(input=3840, off=256, on=4192), model_dtype='float32',
        environment_commit=expected['escape_bench_commit'], environment_sha256=expected['environment_sha256'],
        source_sha256={str(path.relative_to(ROOT)): sha256(path) for path in (ROOT/'src').glob('*.py')},
        bundle_metadata_sha256=None if bundle is None else bundle['metadata_sha256'],
        slurm_job_id=os.environ.get('SLURM_JOB_ID'))
    if bundle and bundle['method']=='SFT':
        manifest['sft_optimizer_updates'] = bundle['evaluation_manifest']['sft_optimizer_updates']
        manifest['sft_samples'] = bundle['evaluation_manifest']['sft_samples']
    (root/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print('Evaluation output:', root, flush=True)
    if args.check:
        result = dict(passed=True, gpu_used=False, model_weights_loaded=False, model_inference_performed=False,
                      adapter_headers_checked=bundle is not None, revision_verification=identity, probes=probes)
        (root/'preflight.json').write_text(json.dumps(result, ensure_ascii=False, indent=2)+'\n')
        print('CPU preflight passed; model inference was NOT tested.', flush=True)
        return 0
    with (root/'events.jsonl').open('x') as stream:
        def log(event, **fields):
            stream.write(json.dumps(dict(event=event, timestamp_kst=entry.base.runner.now(), **fields), ensure_ascii=False, allow_nan=False)+'\n')
            stream.flush()
        log('start', **manifest)
        try:
            model, audit = load_actor(entry, identity['path'], bundle)
            log('model_ready', **audit)
            summary, error = evaluate(entry, model, tokenizer, branches, cfg, args, began, log)
        except Exception as error:
            log('error', error_type=type(error).__name__, message=str(error))
            summary = entry.summary(branches, args, 'error', time.monotonic()-began, 0, 0.)
            (root/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
            log('end', **summary)
            raise
        (root/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
        log('end', **summary)
        if error:
            raise error
        return 0 if summary['reason']=='completed' else 2


if __name__ == '__main__':
    try:
        sys.exit(main())
    except (ValueError, FileNotFoundError, KeyError) as error:
        raise SystemExit(str(error)) from error
