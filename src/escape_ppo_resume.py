"""에피소드 경계에서만 PPO를 재개한다. 기존 NAS 결과는 읽기만 한다."""

import hashlib
import json
from pathlib import Path
import random

import torch
from peft.utils.save_and_load import load_peft_weights, set_peft_model_state_dict


def validate_manifest(previous, current, resume_smoke=False):
    for key in ('model', 'revision', 'game', 'instruction', 'reward'):
        if previous.get(key) != current[key]:
            raise ValueError(f'재개 호환성 불일치: {key}')
    if previous['settings'].get('smoke') or previous['settings'].get('resume_smoke'):
        raise ValueError('smoke 결과를 본 학습의 부모로 사용할 수 없습니다')
    # 초기 정책 경로는 최초 분기에만 사용한다. 재개는 저장된 정책/optimizer를 복원한다.
    ignored = {'updates', 'log_dir', 'resume', 'resume_smoke', 'smoke', 'init_policy'}
    if resume_smoke:
        ignored.update(('eval_turns', 'eval_seeds'))
    for key, value in current['settings'].items():
        legacy_defaults = dict(init_policy=None, eval_hints=False, loop_tracking=False,
                               loop_penalty=0., loop_window=12, loop_visit_threshold=3,
                               segment_reset_end=False)
        if key not in ignored and previous['settings'].get(key, legacy_defaults.get(key)) != value:
            raise ValueError(f'재개 설정 불일치: {key}')
    # 이번에 변경하는 재개 연결 코드 외에 보상·환경·PPO 수학·프롬프트는 동일해야 한다.
    protected = {'train_escape_ppo.py', 'ppo_core.py', 'escape_rewards.py',
                 'escape_training_hints.py', 'play_escape_qwen35.py',
                 'play_escape_deepseek.py', 'qwen35_env/pyproject.toml', 'qwen35_env/uv.lock'}
    protected.update(k for k in current['source_sha256'] if k.startswith('EscapeBench/'))
    if 'escape_loop_reward.py' in previous['source_sha256']:
        protected.add('escape_loop_reward.py')
    for key in protected:
        if previous['source_sha256'].get(key) != current['source_sha256'][key]:
            raise ValueError(f'재개 소스 불일치: {key}')


def read_resume(checkpoint, current_manifest, resume_smoke=False):
    checkpoint = Path(checkpoint).resolve(strict=True)
    parent = checkpoint.parent
    previous = json.loads((parent / 'manifest.json').read_text())
    validate_manifest(previous, current_manifest, resume_smoke)
    # 자체 저장한 tensor·기본형만 읽는다. 임의 pickle 객체를 허용하지 않는다.
    state = torch.load(checkpoint / 'training_state.pt', map_location='cpu', weights_only=True)
    required = {'value_head', 'optimizer', 'update', 'torch_rng', 'cuda_rng', 'random_rng'}
    if not required.issubset(state):
        raise ValueError('체크포인트에 학습 상태가 빠져 있습니다')
    completed = state['update'] + 1
    if completed <= 0 or checkpoint.name != f'checkpoint_{completed:03d}':
        raise ValueError('체크포인트 이름과 업데이트 번호가 다릅니다')
    rollout_path = parent / f'rollout_{completed:03d}.pt'
    samples = torch.load(rollout_path, map_location='cpu', weights_only=True)
    if len(samples) != previous['settings']['rollout_turns']:
        raise ValueError('완료된 rollout의 길이가 설정과 다릅니다')
    last = samples[-1]
    terminal, truncated = bool(last['terminal']), bool(last.get('truncated', False))
    if terminal == truncated:
        raise ValueError('에피소드 종료 경계 체크포인트만 재개할 수 있습니다')
    segment = bool(last.get('segment_truncated', False))
    if segment and (not truncated or not previous['settings'].get('segment_reset_end') or
                    completed != previous['settings']['updates'] +
                    previous.get('initial_train_turns', 0) // previous['settings']['rollout_turns']):
        raise ValueError('분할 실행 경계가 설정과 다릅니다')
    if truncated and not segment and last['episode_turn'] + 1 != previous['settings']['episode_turns']:
        raise ValueError('시간 제한과 에피소드 턴 수가 다릅니다')
    turns = completed * previous['settings']['rollout_turns']
    if state.get('completed_train_turns', turns) != turns:
        raise ValueError('누적 학습 턴 수가 업데이트 수와 다릅니다')
    next_episode_id = last['episode_id'] + 1
    if state.get('next_episode_id', next_episode_id) != next_episode_id:
        raise ValueError('에피소드 번호가 rollout과 다릅니다')
    files = [checkpoint / 'adapter_config.json', checkpoint / 'adapter_model.safetensors',
             checkpoint / 'training_state.pt', rollout_path, parent / 'manifest.json']
    info = dict(parent_run=str(parent), checkpoint=str(checkpoint),
                completed_updates=completed, completed_train_turns=turns,
                next_episode_id=next_episode_id,
                boundary='actual_escape' if terminal else ('segment_limit' if segment else 'episode_limit'),
                policy_origin=previous.get('policy_origin'),
                checkpoint_sha256={str(p.relative_to(parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                                   for p in files})
    return state, info


def restore_adapter(model, checkpoint):
    config = json.loads((Path(checkpoint) / 'adapter_config.json').read_text())
    expected = model.peft_config['default']
    for key in ('r', 'lora_alpha', 'lora_dropout', 'bias', 'use_rslora', 'use_dora'):
        if config.get(key) != getattr(expected, key):
            raise ValueError(f'LoRA 설정 불일치: {key}')
    if set(config['target_modules']) != set(expected.target_modules):
        raise ValueError('LoRA 대상 모듈이 다릅니다')
    weights = load_peft_weights(str(checkpoint), device='cpu')
    result = set_peft_model_state_dict(model, weights)
    if result.unexpected_keys or any('lora_' in key for key in result.missing_keys):
        raise ValueError(f'LoRA 가중치 복원 불일치: {result}')


def restore_training(model, head, optimizer, checkpoint, state):
    restore_adapter(model, checkpoint)
    head.load_state_dict(state['value_head'], strict=True)
    # PyTorch가 각 파라미터 장치로 optimizer 모멘트를 옮긴다.
    optimizer.load_state_dict(state['optimizer'])


def read_policy_origin(checkpoint, current_manifest):
    """새 보상 실험의 초기 정책만 선택한다. optimizer/value/RNG는 읽지 않는다."""
    checkpoint = Path(checkpoint).resolve(strict=True)
    parent = checkpoint.parent
    previous = json.loads((parent / 'manifest.json').read_text())
    for key in ('model', 'revision', 'game', 'instruction'):
        if previous.get(key) != current_manifest[key]:
            raise ValueError(f'초기 정책 호환성 불일치: {key}')
    if previous['settings'].get('smoke') or previous['settings'].get('resume_smoke'):
        raise ValueError('smoke 정책은 본 실험의 초기 정책으로 사용하지 않습니다')
    for key, digest in current_manifest['source_sha256'].items():
        if key.startswith('EscapeBench/') or key in ('play_escape_qwen35.py', 'play_escape_deepseek.py'):
            if previous['source_sha256'].get(key) != digest:
                raise ValueError(f'초기 정책 환경/프롬프트 불일치: {key}')
    if not checkpoint.name.startswith('checkpoint_') or not checkpoint.name[11:].isdigit():
        raise ValueError('checkpoint_NNN 경로를 지정하세요')
    updates = int(checkpoint.name[11:])
    files = [parent / 'manifest.json', checkpoint / 'adapter_config.json',
             checkpoint / 'adapter_model.safetensors']
    return dict(parent_run=str(parent), checkpoint=str(checkpoint), mode='policy_only',
                parent_updates=updates,
                parent_train_turns=updates * previous['settings']['rollout_turns'],
                reset=['value_head', 'optimizer', 'rng', 'episode', 'update_counter'],
                sha256={str(p.relative_to(parent)): hashlib.sha256(p.read_bytes()).hexdigest()
                        for p in files})


def restore_rng(state):
    # 모델 생성·사전 평가가 소비한 난수는 버리고 체크포인트 시점으로 돌아간다.
    if len(state['cuda_rng']) != torch.cuda.device_count():
        raise ValueError('체크포인트와 현재 CUDA 장치 수가 다릅니다')
    torch.set_rng_state(state['torch_rng'])
    torch.cuda.set_rng_state_all(state['cuda_rng'])
    random.setstate(state['random_rng'])


def save_checkpoint(root, model, head, optimizer, samples, update, completed_train_turns):
    checkpoint = root / f'checkpoint_{update + 1:03d}'
    pending = root / f'.checkpoint_{update + 1:03d}_pending'
    pending.mkdir(exist_ok=False)
    model.save_pretrained(pending, safe_serialization=True)
    torch.save(samples, root / f'rollout_{update + 1:03d}.pt')
    torch.save(dict(value_head=head.state_dict(), optimizer=optimizer.state_dict(),
                    update=update, completed_train_turns=completed_train_turns,
                    next_episode_id=samples[-1]['episode_id'] + 1,
                    torch_rng=torch.get_rng_state(), cuda_rng=torch.cuda.get_rng_state_all(),
                    random_rng=random.getstate()), pending / 'training_state.pt')
    # 저장이 끝난 디렉터리만 checkpoint_NNN 이름으로 공개한다.
    pending.rename(checkpoint)
    return checkpoint
