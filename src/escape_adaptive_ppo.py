"""선택적 추론의 PPO 수집·평가·체크포인트 연결. 기존 동결 평가를 보존한다."""

import copy
import json
from pathlib import Path
import random

import torch

import escape_adaptive_thinking as adaptive
import train_escape_ppo_qwen35_9b_followup as followup

trainer, goal = followup.trainer, followup.goal
TRAINING_PROTOCOL = 'adaptive_token_ppo_v1'
REFERENCE_RUN = goal.LOG_ROOT/'ppo_followup/20261126_005959_ced7c3d7'
REFERENCE_SHA256 = '8cd2a1ed8d6c46242d84037361d9a967af747dd4f46b9acd705e6d0fb694bb93'
DEFAULT_POLICY = goal.LOG_ROOT/'ppo_followup/20261125_130522_59566bfb/checkpoint_032'


def selected_generation(generation, selected):
    config = copy.deepcopy(generation)
    config.max_new_tokens = selected.max_new_tokens
    return config


def bootstrap_value(model, head, tokenizer, episode, args):
    # 다음 행동에서 사용될 모드/프롬프트의 가치를 구한다. 카운터는 진행하지 않는다.
    selected = adaptive.turn_args(args, episode.reasoning_controller.thinking)
    return trainer.bootstrap_value(model, head, tokenizer, episode, selected)


def collect_rollout(model, head, tokenizer, generation, episode, args, log, game_path,
                    update, training_episodes, final_update=False):
    samples = []
    for index in range(args.rollout_turns):
        ended = trainer.episode_end_reason(episode, args)
        if ended:
            finished = dict(**episode.summary(), end_reason=ended)
            training_episodes.append(finished)
            log('training_episode_end', **finished)
            episode = followup.new_episode(game_path, args, episode.episode_id+1)
        active = episode.reasoning_controller.thinking
        streak = episode.reasoning_controller.streak
        selected = adaptive.turn_args(args, active)
        sample = trainer.collect_turn(model, head, tokenizer, selected_generation(generation, selected),
            episode, selected, log, 'train', args.seed, update, training=True)
        # 생성된 추론/닫는 경계/명령/EOS 전체의 토큰 확률을 그대로 사용한다.
        # 정규화한 실행 명령을 토큰 재계산에 사용하지 않는다.
        sample.update(thinking=active, generation_protocol=adaptive.MODE,
            max_new_tokens=selected.max_new_tokens, context_limit=selected.context_limit,
            failure_streak_before=streak, failure_streak_after=episode.reasoning_controller.streak,
            episode_id=episode.episode_id, episode_turn=episode.turn-1)
        limited = trainer.episode_end_reason(episode, args) == 'episode_limit'
        segment = final_update and index == args.rollout_turns-1 and not sample['terminal'] and not limited
        sample['truncated'] = limited or segment
        if segment:
            sample['segment_truncated'] = True
        if sample['truncated']:
            sample['timeout_value'] = bootstrap_value(model, head, tokenizer, episode, args)
            log('time_limit', episode_id=episode.episode_id, turns=episode.turn,
                timeout_value=sample['timeout_value'], segment_limit=segment,
                bootstrap_thinking=episode.reasoning_controller.thinking)
        samples.append(sample)
    return samples, episode


def evaluate(model, head, tokenizer, generation, args, log, game_path, phase, **unused):
    # 평가에서는 optimizer/가치 계산 없이 동일한 전환·파서·예산을 사용한다.
    summaries = []
    for seed in args.eval_seeds:
        torch.manual_seed(seed)
        random.seed(seed)
        episode = followup.new_episode(game_path, args)
        for _ in range(args.eval_turns):
            selected = adaptive.turn_args(args, episode.reasoning_controller.thinking)
            trainer.collect_turn(model, head, tokenizer, selected_generation(generation, selected),
                episode, selected, log, phase, seed, training=False)
            if trainer.actual_escape(episode.game):
                break
        summary = dict(phase=phase, seed=seed, evaluation_hints=args.eval_hints, **episode.summary())
        summaries.append(summary)
        log('evaluation', **summary)
    return summaries


def validate_reference(current):
    path = REFERENCE_RUN/'manifest.json'
    if goal.sha256(path) != REFERENCE_SHA256:
        raise ValueError('성공한 선택적 평가 기준 manifest 해시가 다릅니다')
    reference = json.loads(path.read_text())
    comparable = dict(reference, adaptive_reasoning=dict(reference['adaptive_reasoning'], training_allowed=True))
    for key in ('model', 'revision', 'game', 'instruction', 'base_instruction', 'memo', 'reward',
                'input_protocol', 'generation_protocol', 'instruction_by_mode', 'adaptive_reasoning'):
        if current[key] != comparable[key]:
            raise ValueError(f'성공한 선택적 평가 조건 불일치: {key}')
    # 학습 길이/평가 표본 수만 변경 가능하다. 프롬프트/힌트/보상/샘플링은 고정한다.
    keys = set(goal.EVAL_KEYS) - {'episode_turns', 'eval_turns', 'eval_seeds'}
    keys.update(('adaptive_thinking', 'reasoning_trigger', 'structured_prompt', 'concise_thinking'))
    for key in keys:
        if current['settings'][key] != reference['settings'][key]:
            raise ValueError(f'선택적 평가 설정 불일치: {key}')
    for name, digest in reference['source_sha256'].items():
        if name.endswith('.py') or name.startswith('EscapeBench/') or name.startswith('qwen35_env/'):
            if current['source_sha256'].get(name) != digest:
                raise ValueError(f'보존된 기준 소스 불일치: {name}')
    return reference


def validate_resume(previous, current):
    if previous.get('training_protocol') != TRAINING_PROTOCOL:
        raise ValueError('이전 OFF PPO는 --init_policy로 시작하세요')
    for key in ('model', 'revision', 'game', 'instruction', 'memo', 'reward', 'input_protocol',
                'generation_protocol', 'adaptive_reasoning', 'instruction_by_mode', 'training_protocol'):
        if previous[key] != current[key]:
            raise ValueError(f'학습 체크포인트 불일치: {key}')
    ignored = {'check', 'updates', 'log_dir', 'resume', 'init_policy', 'eval_checkpoint',
               'reset_episode_on_resume', 'eval_turns', 'eval_seeds'}
    for key in set(previous['settings']) | set(current['settings']):
        if key not in ignored and previous['settings'].get(key) != current['settings'].get(key):
            raise ValueError(f'학습 설정 불일치: {key}')
    for key, digest in previous['source_sha256'].items():
        if key.endswith('.py') or key.startswith('EscapeBench/') or key.startswith('qwen35_env/'):
            if current['source_sha256'].get(key) != digest:
                raise ValueError(f'학습 소스 불일치: {key}')


def read_checkpoint(path, current, mode, reset_episode=False):
    if mode not in ('policy', 'resume', 'evaluate'):
        raise ValueError('체크포인트 사용 모드가 잘못됐습니다')
    reference = validate_reference(current)
    path = Path(path).resolve(strict=True)
    previous = json.loads((path.parent/'manifest.json').read_text())
    if previous.get('training_protocol') != TRAINING_PROTOCOL:
        if mode != 'policy':
            raise ValueError('OFF PPO 초기 정책에는 --init_policy를 사용하세요')
        # 검증된 동결 평가의 전환 검사와 가중치 해시를 모두 재사용한다.
        _, origin = followup.read_checkpoint(path, reference, 'evaluate')
        if origin['sha256'] != reference['policy_origin']['sha256']:
            raise ValueError('job1125와 다른 초기 정책입니다')
        origin.update(mode='policy_only', parent_updates=32, parent_train_turns=1024,
            reset=['value_head', 'optimizer', 'rng', 'episode', 'update_counter'],
            transition=TRAINING_PROTOCOL)
        return None, origin
    validate_resume(previous, current)
    config = json.loads((path/'adapter_config.json').read_text())
    if (config['r'] != current['settings']['lora_rank'] or config['lora_alpha'] != 2*config['r']
            or config['lora_dropout'] != 0 or config['bias'] != 'none'
            or set(config['target_modules']) != set(trainer.LORA_TARGETS)):
        raise ValueError('LoRA 구조가 다릅니다')
    files = [path.parent/'manifest.json', path/'adapter_config.json', path/'adapter_model.safetensors']
    state = None
    origin = dict(mode=mode, checkpoint=str(path), parent_run=str(path.parent),
        completed_updates=0, completed_train_turns=0, next_episode_id=0, exact_environment_resume=False)
    if mode == 'resume':
        state = torch.load(path/'training_state.pt', map_location='cpu', weights_only=True)
        required = {'value_head','optimizer','update','completed_train_turns','next_episode_id',
                    'torch_rng','cuda_rng','random_rng'}
        if not required.issubset(state):
            raise ValueError('학습 상태가 불완전합니다')
        completed = state['update']+1
        if completed < 1 or path.name != f'checkpoint_{completed:03d}':
            raise ValueError('체크포인트 번호가 다릅니다')
        rollout = path.parent/f'rollout_{completed:03d}.pt'
        samples = torch.load(rollout, map_location='cpu', weights_only=True)
        if len(samples) != previous['settings']['rollout_turns']:
            raise ValueError('수집 길이가 다릅니다')
        last = samples[-1]
        terminal, truncated = last['terminal'], last.get('truncated', False)
        if terminal and truncated or truncated and 'timeout_value' not in last:
            raise ValueError('종료/시간 제한 판정이 모순입니다')
        if truncated and not last.get('segment_truncated') and last['episode_turn']+1 != previous['settings']['episode_turns']:
            raise ValueError('에피소드 종료 위치가 다릅니다')
        if last.get('segment_truncated') and (not truncated or completed != previous['initial_updates']+previous['settings']['updates']):
            raise ValueError('학습 구간 종료 위치가 다릅니다')
        boundary = terminal or truncated
        if not boundary and not reset_episode:
            raise ValueError('게임 상태는 저장하지 않습니다. --reset_episode_on_resume를 명시하세요')
        turns = state['completed_train_turns']
        if turns != completed*previous['settings']['rollout_turns'] or state['next_episode_id'] != last['episode_id']+1:
            raise ValueError('학습/에피소드 카운터가 다릅니다')
        origin.update(completed_updates=completed, completed_train_turns=turns,
            next_episode_id=state['next_episode_id'], recovery='episode_boundary' if boundary else 'explicit_episode_reset',
            discarded_game_turns=0 if boundary else last['episode_turn']+1)
        files.extend([path/'training_state.pt', rollout])
    origin['sha256'] = {str(f.relative_to(path.parent)):goal.sha256(f) for f in files}
    return state, origin
