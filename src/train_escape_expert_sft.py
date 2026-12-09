"""원본 9B의 새 LoRA에 검증된 Plan+Action 시범을 학습한다. PPO와 별도 저장한다."""
import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import random
import shutil
import time
import uuid
from zoneinfo import ZoneInfo

import torch
from train_escape_ppo_qwen35_9b_potential import policy_stats
import train_escape_ppo_qwen35 as lora
import play_escape_qwen35_9b_batch_scenarios as runtime

PROTOCOL = 'escape_expert_bc_v1'
DEFAULT_DATA = Path('/mnt/nas/jaehyun/RL_Project/logs/expert_demonstrations/train_corrections_20261203_v2/sft.jsonl')
ROOT = Path(__file__).resolve().parents[1]
BASELINE = Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/batch_scenarios_baseline/20261129_234215_c603cbd0')


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read_data(path):
    with Path(path).open() as stream:
        rows = [json.loads(line) for line in stream]
    seen = set()
    for row in rows:
        prompt, response = row['prompt_input_ids'], row['response_token_ids']
        if row['game'] not in ('game1-1-easy','game2-1-easy') or row['thinking']:
            raise ValueError('두 Train 환경의 검증된 OFF 시범만 지원합니다')
        if not prompt or not response or len(prompt)>3840 or len(response)>256:
            raise ValueError('입력 또는 출력 토큰 예산이 잘못됐습니다')
        if row['input_ids'] != prompt+response or row['labels'] != [-100]*len(prompt)+response:
            raise ValueError('프롬프트 마스킹 또는 정답 토큰 불일치')
        target = row['assistant_target']
        if not target.startswith('Plan: ') or target.count('\nAction: ') != 1:
            raise ValueError('Plan+Action 형식 불일치')
        if '## Exploration decisions' in row['input_messages'][0]['content']:
            raise ValueError('추가 ICL 지침이 포함됐습니다')
        if row['id'] in seen:
            raise ValueError('중복 sample id')
        seen.add(row['id'])
    if not rows:
        raise ValueError('학습 데이터가 없습니다')
    return rows


def action_loss(model, row):
    """프롬프트 다음 토큰부터 EOS까지의 평균 NLL. 행동마다 동일한 가중치를 준다."""
    device = model.get_input_embeddings().weight.device
    ids = torch.tensor([row['input_ids']], device=device)
    logp, _ = policy_stats(model, None, ids, len(row['response_token_ids']), temperature=1., with_value=False)
    return -logp.mean()


def monitor(model, rows, indices):
    was_training = model.training
    model.eval()
    try:
        with torch.no_grad():
            values = [float(action_loss(model, rows[i])) for i in indices]
        return dict(sample_ids=[rows[i]['id'] for i in indices], nll=values, mean_nll=sum(values)/len(values),
                    scope='학습 표본의 teacher-forcing loss 확인이며 별도 평가 성능이 아님')
    finally:
        model.train(was_training)


def save_checkpoint(root, model, optimizer, cursor, updates, order, manifest, initial_monitor):
    target = root/f'checkpoint_{updates:04d}'
    temp = root/(target.name+'.writing')
    if temp.exists():
        shutil.rmtree(temp)
    temp.mkdir()
    model.save_pretrained(temp/'adapter', safe_serialization=True)
    state = dict(protocol=PROTOCOL, cursor=cursor, updates=updates, order=order,
                 optimizer=optimizer.state_dict(), torch_rng=torch.get_rng_state(),
                 cuda_rng=torch.cuda.get_rng_state_all(), initial_monitor=initial_monitor)
    torch.save(state, temp/'training.pt')
    (temp/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    (temp/'progress.json').write_text(json.dumps(dict(cursor=cursor, updates=updates, total=len(order)), indent=2)+'\n')
    (temp/'integrity.json').write_text(json.dumps({str(p.relative_to(temp)):sha(p) for p in temp.rglob('*') if p.is_file()}, indent=2)+'\n')
    if target.exists():
        # 동일 step의 마지막 저장은 내용이 같으므로 기존 완성본을 유지한다.
        shutil.rmtree(temp)
    else:
        temp.rename(target)
    latest_temp = root/'latest.tmp'
    latest_temp.write_text(str(target)+'\n')
    latest_temp.replace(root/'latest_checkpoint.txt')
    return target


def validate_checkpoint(path):
    hashes = json.loads((path/'integrity.json').read_text())
    required = {'adapter/adapter_model.safetensors','adapter/adapter_config.json','training.pt','manifest.json','progress.json'}
    if not required.issubset(hashes):
        raise ValueError('체크포인트 필수 파일이 없습니다')
    for name, expected in hashes.items():
        if Path(name).is_absolute() or '..' in Path(name).parts or sha(path/name) != expected:
            raise ValueError('체크포인트 무결성 불일치: '+name)


def restore_checkpoint(path, model, optimizer, order):
    """어댑터·optimizer·샘플 위치·난수열을 함께 복원한다."""
    from peft import get_peft_model_state_dict, set_peft_model_state_dict
    from safetensors.torch import load_file
    validate_checkpoint(path)
    loaded = load_file(str(path/'adapter'/'adapter_model.safetensors'))
    expected = get_peft_model_state_dict(model)
    if set(expected) != set(loaded):
        raise ValueError('adapter 파라미터 이름 불일치')
    for key in expected:
        if expected[key].shape != loaded[key].shape:
            raise ValueError('adapter 파라미터 크기 불일치')
    set_peft_model_state_dict(model, loaded)
    for key, value in get_peft_model_state_dict(model).items():
        if not torch.equal(value.detach().cpu(), loaded[key]):
            raise ValueError('adapter 복원 결과 불일치')
    state = torch.load(path/'training.pt', map_location='cpu', weights_only=False)
    if state['protocol'] != PROTOCOL or state['order'] != order:
        raise ValueError('재개 순서 불일치')
    optimizer.load_state_dict(state['optimizer'])
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])
    return state


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, default=DEFAULT_DATA)
    p.add_argument('--output', type=Path)
    p.add_argument('--resume', type=Path)
    p.add_argument('--check', action='store_true')
    p.add_argument('--epochs', type=int, default=1)
    p.add_argument('--learning_rate', type=float, default=1e-5)
    p.add_argument('--lora_rank', type=int, default=8)
    p.add_argument('--accumulation', type=int, default=8)
    p.add_argument('--seed', type=int, default=3701)
    p.add_argument('--soft_minutes', type=float, default=50.)
    p.add_argument('--save_every', type=int, default=8)
    args = p.parse_args(argv)
    if args.epochs < 1 or args.accumulation < 1 or args.save_every < 1 or args.soft_minutes < 1:
        p.error('학습·저장 간격과 시간은 양수여야 합니다')
    began = time.monotonic()
    torch.set_num_threads(min(4, os.cpu_count() or 1))
    rows = read_data(args.data)
    tokenizer = runtime.base.AutoTokenizer.from_pretrained(runtime.base.goal.verified_snapshot(), local_files_only=True)
    baseline = json.loads((BASELINE/'manifest.json').read_text())
    if runtime.batch.plan_instruction(False) != baseline['instruction_by_mode']['off']:
        raise ValueError('현재 프롬프트와 Baseline 프롬프트가 다릅니다')
    for row in rows:
        if not row['input_messages'][0]['content'].startswith(baseline['instruction_by_mode']['off']):
            raise ValueError('시범 입력 지침과 Baseline이 다릅니다')
        if tokenizer.encode(row['assistant_target']+tokenizer.eos_token, add_special_tokens=False) != row['response_token_ids']:
            raise ValueError('정답과 응답 토큰이 일치하지 않습니다')
    config = dict(protocol=PROTOCOL, data=str(args.data.resolve()), data_sha256=sha(args.data), samples=len(rows),
                  epochs=args.epochs, learning_rate=args.learning_rate, lora_rank=args.lora_rank,
                  accumulation=args.accumulation, seed=args.seed, dtype='float32',
                  objective='행동별 평균 response-only NLL; prompt loss=0; Plan+Action+EOS',
                  original_base=str(runtime.base.goal.verified_snapshot()), train_games=['game1-1-easy','game2-1-easy'],
                  test_used=False, prompt_changed=False, ppo_updates=0)
    if args.check:
        print(json.dumps(dict(passed=True, gpu_used=False, **config), ensure_ascii=False, indent=2)); return
    if not os.environ.get('SLURM_JOB_ID') or torch.cuda.device_count() != 1:
        raise RuntimeError('Slurm에서 GPU 한 장을 할당받아 실행해야 합니다')
    stamp = datetime.now(ZoneInfo('Asia/Seoul')).strftime('%Y%m%d_%H%M%S')
    root = args.output or Path('/mnt/nas/jaehyun/RL_Project/logs/qwen35_9b/expert_sft')/(stamp+'_'+uuid.uuid4().hex[:8])
    root.mkdir(parents=True, exist_ok=False)
    sources = root/'source'; sources.mkdir()
    source_hashes = {}
    for path in (ROOT/'src').glob('*.py'):
        shutil.copy2(path, sources/path.name); source_hashes[path.name] = sha(path)
    shutil.copy2(args.data, root/'sft.jsonl')
    manifest = dict(config=config, baseline_run=str(BASELINE), instruction_by_mode=baseline['instruction_by_mode'], created_kst=datetime.now(ZoneInfo('Asia/Seoul')).isoformat(),
                    job_id=os.environ['SLURM_JOB_ID'], resume=str(args.resume) if args.resume else None,
                    source_hashes=source_hashes, limitations=['OFF 시범만 학습', '4개 경로와 Train 교정 상태; 시나리오 암기 가능'])
    (root/'manifest.json').write_text(json.dumps(manifest, ensure_ascii=False, indent=2)+'\n')
    print('RUN_DIR='+str(root), flush=True)
    random.seed(args.seed); torch.manual_seed(args.seed); torch.cuda.manual_seed_all(args.seed)
    model, audit = runtime.base.runner.load_text_model(runtime.base.goal.verified_snapshot())
    model.float()
    model, targets = lora.attach_lora(model, args.lora_rank)
    parameters = [v for v in model.parameters() if v.requires_grad]
    optimizer = torch.optim.AdamW(parameters, lr=args.learning_rate, eps=1e-5, weight_decay=0.)
    order = []
    rng = random.Random(args.seed)
    for _ in range(args.epochs):
        indices = list(range(len(rows))); rng.shuffle(indices); order.extend(indices)
    cursor, updates = 0, 0
    monitor_indices = list(dict.fromkeys([0, len(rows)//3, 2*len(rows)//3, len(rows)-1]))
    initial_monitor = None
    if args.resume:
        old = json.loads((args.resume/'manifest.json').read_text())
        if old['config'] != config:
            raise ValueError('재개할 학습 설정 또는 데이터 해시가 다릅니다')
        # 학습 소스 변경은 명시적인 별도 실험으로 취급한다.
        for name in ('train_escape_expert_sft.py','train_escape_ppo_qwen35_9b_potential.py','train_escape_ppo_qwen35.py'):
            if old['source_hashes'][name] != source_hashes[name]:
                raise ValueError('재개 학습 코드 해시 불일치: '+name)
        state = restore_checkpoint(args.resume, model, optimizer, order)
        cursor, updates = state['cursor'], state['updates']
        initial_monitor = state['initial_monitor']
    with (root/'events.jsonl').open('x') as stream:
        def log(event, **kw):
            record = dict(event=event, elapsed_seconds=time.monotonic()-began, **kw)
            line = json.dumps(record, ensure_ascii=False, allow_nan=False)
            stream.write(line+'\n'); stream.flush(); print(line, flush=True)
        log('model_ready', trainable_parameters=sum(v.numel() for v in parameters), lora_modules=len(targets),
            resumed=bool(args.resume), samples_total=len(order), samples_consumed=cursor)
        if initial_monitor is None:
            initial_monitor = monitor(model, rows, monitor_indices)
            log('initial_training_monitor', **initial_monitor)
        # 초기 adapter도 보관하여 학습 전후의 정책 비교를 가능하게 한다.
        checkpoint = save_checkpoint(root, model, optimizer, cursor, updates, order, manifest, initial_monitor)
        model.train()
        reason = 'completed'
        while cursor < len(order):
            if time.monotonic()-began >= args.soft_minutes*60:
                reason = 'time_budget_checkpointed'; break
            ids = order[cursor:cursor+args.accumulation]
            optimizer.zero_grad(set_to_none=True)
            losses = []
            started = time.monotonic()
            for i in ids:
                loss = action_loss(model, rows[i])
                if not torch.isfinite(loss):
                    raise FloatingPointError('유한하지 않은 SFT loss')
                losses.append(float(loss.detach()))
                (loss/len(ids)).backward()
            norm = torch.nn.utils.clip_grad_norm_(parameters, 1., error_if_nonfinite=True)
            optimizer.step()
            if not all(torch.isfinite(v).all() for v in parameters):
                raise FloatingPointError('유한하지 않은 adapter 가중치')
            cursor += len(ids); updates += 1
            log('update', update=updates, samples_consumed=cursor, samples_total=len(order),
                sample_ids=[rows[i]['id'] for i in ids], mean_nll=sum(losses)/len(losses),
                grad_norm_before_clip=float(norm), update_seconds=time.monotonic()-started,
                peak_allocated_gb=torch.cuda.max_memory_allocated()/1024**3)
            if updates % args.save_every == 0:
                checkpoint = save_checkpoint(root, model, optimizer, cursor, updates, order, manifest, initial_monitor)
                log('checkpoint', path=str(checkpoint))
        checkpoint = save_checkpoint(root, model, optimizer, cursor, updates, order, manifest, initial_monitor)
        final_monitor = monitor(model, rows, monitor_indices)
        changed = sum(float(v.detach().abs().sum()) for name,v in model.named_parameters() if 'lora_B' in name)
        if updates and (not math.isfinite(changed) or changed <= 0):
            raise AssertionError('adapter가 업데이트되지 않았습니다')
        summary = dict(reason=reason, updates=updates, samples_consumed=cursor, samples_total=len(order),
                       checkpoint=str(checkpoint), lora_b_abs_sum=changed,
                       initial_training_monitor=initial_monitor, final_training_monitor=final_monitor,
                       escape_ability_evaluated=False)
        (root/'summary.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2)+'\n')
        log('end', **summary)


if __name__ == '__main__':
    main()
