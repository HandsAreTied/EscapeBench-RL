"""힌트 PPO의 동결032 reference 및 미니배치 경계 재개."""
from collections import Counter
from contextlib import contextmanager
import copy
import hashlib
import time

import torch
from peft.utils.save_and_load import get_peft_model_state_dict, set_peft_model_state_dict

from escape_honeypot import ending
from ppo_core import ppo_losses
from train_escape_ppo_qwen35 import runner, policy_stats, prepare_advantages


def activate_policy(model, training=True):
    model.set_adapter('default')
    for name, parameter in model.named_parameters():
        parameter.requires_grad_(training and '.default.' in name and 'lora_' in name)


@contextmanager
def frozen_reference(model):
    flags = {name: p.requires_grad for name, p in model.named_parameters()}
    model.set_adapter('reference')
    model.requires_grad_(False)
    try:
        yield
    finally:
        model.set_adapter('default')
        for name, p in model.named_parameters():
            p.requires_grad_(flags[name])


def adapter_state(model, name='default'):
    return {key: value.detach().cpu().clone() for key, value in
            get_peft_model_state_dict(model, adapter_name=name).items()}


def restore_adapter_state(model, state, name='default'):
    result = set_peft_model_state_dict(model, state, adapter_name=name)
    missing = [k for k in result.missing_keys if 'lora_' in k and f'.{name}.' in k]
    if result.unexpected_keys or missing:
        raise ValueError(f'어댑터 복원 불일치: {result.unexpected_keys}, {missing}')


def tensor_digest(state):
    h = hashlib.sha256()
    for key, tensor in sorted(state.items()):
        h.update(key.encode()); h.update(str(tensor.dtype).encode()); h.update(str(tuple(tensor.shape)).encode())
        h.update(tensor.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()


def finish_action(episode, tokenizer, output, args, truncated=False):
    result = episode.react_to_output(episode.game, output, truncated=truncated)
    scored = episode.tracker.score(episode.game, result)
    if result['engine_error'] and not result['target_errors']:
        raise RuntimeError(result['feedback'])
    if result['actual_escape'] != scored['actual_escape']:
        raise ValueError('실제 탈출 판정 불일치')
    if result['action_outcome'] == 'memo' and scored['reward'] != 0:
        raise ValueError('memo 보상은0이어야 합니다')
    episode.history.append(dict(position=result['scene_before'], action=result['action'],
                                parse_error=result['parse_error'], feedback=result['feedback']))
    episode.counts[result['action_outcome']] += 1
    episode.total_reward += scored['reward']
    episode.turn += 1
    if episode.hints:
        episode.hints.observe(result, scored)
    return {**result, **scored}


def collect_turn(model, head, tokenizer, generation, episode, args, log, training):
    selected = episode.select(args)
    config = copy.deepcopy(generation); config.max_new_tokens = selected.max_new_tokens
    observation, messages, prompt, inputs, dropped = episode.inputs(tokenizer, selected)
    hint = copy.deepcopy(episode.current_hint())
    if hint:
        episode.hint_turns_seen += 1
        if episode.fresh_hint():
            episode.hint_count += 1
    device = next(model.parameters()).device
    prompt_length = inputs['input_ids'].shape[1]; started = time.monotonic()
    model.eval()
    sample = None
    with torch.no_grad():
        output = model.generate(**inputs.to(device), generation_config=config)
        response = output[0, prompt_length:].tolist()
        if not response:
            raise ValueError('생성 응답이 없습니다')
        decoded = runner.decode_response(tokenizer, response, config)
        if training:
            old, values = policy_stats(model, head, output, len(response), args.temperature)
            with frozen_reference(model):
                reference, _ = policy_stats(model, head, output, len(response), args.temperature, with_values=False)
            sample = dict(input_ids=output.detach().cpu(), old_log_probs=old.detach().cpu(),
                old_values=values.detach().cpu(), ref_log_probs=reference.detach().cpu())
    turn = episode.turn
    result = finish_action(episode, tokenizer, decoded['output_without_eos'], selected,
                           decoded['generation_truncated'])
    log('step', episode_id=episode.episode_id, turn=turn, hint=hint, observation=observation,
        input_messages=messages, input_token_ids=output[0, :prompt_length].tolist(),
        response_token_ids=response, prompt_sha256=hashlib.sha256(prompt.encode()).hexdigest(),
        dropped_history_turns=dropped, generated_tokens=len(response),
        seconds=time.monotonic()-started, **decoded, **result)
    if training:
        sample.update(reward=result['reward'], terminal=result['game_done'], truncated=False,
                      episode_id=episode.episode_id, episode_turn=turn, thinking=selected.thinking)
    return sample


def bootstrap(model, head, tokenizer, episode, args):
    if ending(episode.game):
        return 0.
    # 가치 평가용 입력 준비는 실제 행동 노출/메모/힌트 상태를 바꾸지 않는다.
    from escape_honeypot_state import snapshot_episode, restore_episode
    saved = snapshot_episode(episode)
    try:
        selected = episode.select(args)
        _, _, _, inputs, _ = episode.inputs(tokenizer, selected)
        device = next(model.parameters()).device
        model.eval()
        with torch.no_grad():
            out = model(**inputs.to(device), use_cache=False, output_hidden_states=True,
                        logits_to_keep=1, return_dict=True)
            return float(head(out.hidden_states[-1][0, -1].float()).squeeze())
    finally:
        restored = restore_episode(saved)
        episode.__dict__.clear()
        episode.__dict__.update(restored.__dict__)


def start_update(samples, args, model):
    # 각 에피소드의 실제 종료/시간상한 표식이 있어 리셋 사이의 GAE는 끊어진다.
    std = prepare_advantages(samples, 0., args)
    import random
    order = list(range(len(samples))); random.shuffle(order)
    return dict(order=order, cursor=0, optimizer_steps=0, consumed_turns=0,
                stopped=False, sums={}, advantage_std=std, initial_adapter=adapter_state(model))


def update_minibatch(model, head, optimizer, samples, args, state):
    """한 완결 optimizer step만 수행한다. 반환 후에는 gradient가 남지 않는다."""
    if state['stopped'] or state['cursor'] >= len(state['order']):
        return None
    indices = state['order'][state['cursor']:state['cursor']+args.minibatch_turns]
    batch = [samples[i] for i in indices]
    total = sum(len(s['old_values']) for s in batch)
    device = next(model.parameters()).device
    model.train(); head.train(); optimizer.zero_grad(set_to_none=True)
    stats = Counter()
    for sample in batch:
        size = len(sample['old_values'])
        probs, values = policy_stats(model, head, sample['input_ids'].to(device), size, args.temperature)
        old, old_value, advantage, returns = [sample[k].to(device) for k in
                                             ('old_log_probs', 'old_values', 'advantages', 'returns')]
        policy, value, kl, fraction = ppo_losses(probs, old, values, old_value, advantage, returns,
                                                args.clip, args.value_clip)
        loss = policy + args.value_coef * value
        if not torch.isfinite(loss):
            raise FloatingPointError('Nonfinite PPO loss')
        if float(kl) > args.target_kl:
            optimizer.zero_grad(set_to_none=True); model.eval()
            state['stopped'] = True
            return dict(kl_early_stop=True, approx_kl=float(kl))
        weight = size/total
        (weight*loss).backward()
        for key, tensor in [('policy_loss', policy), ('value_loss', value), ('approx_kl', kl), ('clip_fraction', fraction)]:
            stats[key] += float(tensor.detach())*weight
    parameters = [p for p in model.parameters() if p.requires_grad]+list(head.parameters())
    stats['grad_norm'] = float(torch.nn.utils.clip_grad_norm_(parameters, args.max_grad_norm, error_if_nonfinite=True))
    optimizer.step(); optimizer.zero_grad(set_to_none=True); model.eval()
    state['cursor'] += len(indices); state['optimizer_steps'] += 1; state['consumed_turns'] += len(indices)
    for key, value in stats.items():
        state['sums'][key] = state['sums'].get(key, 0.) + value
    return dict(stats, kl_early_stop=False)


def update_summary(model, state):
    current = adapter_state(model)
    delta = sum(float((current[k]-v).float().square().sum()) for k, v in state['initial_adapter'].items())**.5
    return dict(optimizer_steps=state['optimizer_steps'], consumed_turns=state['consumed_turns'],
                kl_early_stop=state['stopped'], adapter_delta_l2=delta,
                consumed_indices=state['order'][:state['cursor']],
                means={k:v/max(1, state['optimizer_steps']) for k, v in state['sums'].items()})
