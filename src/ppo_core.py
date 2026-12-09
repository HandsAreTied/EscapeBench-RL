"""생성 토큰에 대한 PPO 목적함수와 턴 경계를 반영한 GAE."""

import torch


def token_gae(rewards, values, discounts, traces, bootstrap=0.0):
    """프롬프트는 제외한다. 턴 내부는 할인하지 않고 턴 경계에서만 할인한다."""
    if not (rewards.shape == values.shape == discounts.shape == traces.shape):
        raise ValueError('GAE tensor shapes must match')
    advantage = torch.zeros_like(values)
    next_value = torch.as_tensor(bootstrap, dtype=values.dtype, device=values.device)
    carry = torch.zeros_like(next_value)
    for index in range(len(values) - 1, -1, -1):
        delta = rewards[index] + discounts[index] * next_value - values[index]
        carry = delta + discounts[index] * traces[index] * carry
        advantage[index] = carry
        next_value = values[index]
    return advantage, advantage + values


def ppo_losses(log_probs, old_log_probs, values, old_values, advantages, returns,
               clip=0.2, value_clip=0.2):
    log_ratio = log_probs - old_log_probs
    ratio = log_ratio.exp()
    policy = torch.maximum(-advantages * ratio,
                           -advantages * ratio.clamp(1 - clip, 1 + clip)).mean()
    clipped_values = old_values + (values - old_values).clamp(-value_clip, value_clip)
    value = 0.5 * torch.maximum((values - returns).square(),
                                (clipped_values - returns).square()).mean()
    with torch.no_grad():
        approx_kl = ((ratio - 1) - log_ratio).mean()
        clip_fraction = ((ratio - 1).abs() > clip).float().mean()
    return policy, value, approx_kl, clip_fraction


def sampled_log_probs(logits, targets, temperature):
    """생성 때와 같은 온도의 분포를 사용한다. 어휘 축의 메모리를 나눠 쓴다."""
    parts = []
    for start in range(0, len(targets), 128):
        scores = logits[start:start + 128].float() / temperature
        chosen = scores.gather(-1, targets[start:start + 128, None]).squeeze(-1)
        parts.append(chosen - torch.logsumexp(scores, dim=-1))
    return torch.cat(parts)
