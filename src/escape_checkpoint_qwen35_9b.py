"""9B 전용 체크포인트 검증. 게임 상태 없는 복구는 명시적 초기화로 구분한다."""

import json
from pathlib import Path

import torch

import play_escape_qwen35_9b_goal as goal
from escape_ppo_resume import restore_adapter, restore_training, restore_rng
from escape_input_protocol import PROTOCOL, input_instruction, memo_instruction
from escape_thinking_eval import validation_view
import escape_budget_eval as budget_eval
import escape_concise_thinking as concise_eval
import escape_structured_prompt as structured_eval
import escape_adaptive_thinking as adaptive_eval


def validate_parent(previous, current, mode):
    if mode not in ('resume', 'policy', 'evaluate'):
        raise ValueError('체크포인트 사용 모드가 잘못됐습니다')
    if current['settings'].get('adaptive_thinking') or current.get('generation_protocol') == adaptive_eval.MODE:
        current = adaptive_eval.validation_view(previous,current,mode)
    elif current['settings'].get('structured_prompt'):
        current = structured_eval.validation_view(previous, current, mode)
    elif current['settings'].get('concise_thinking'):
        current = concise_eval.validation_view(previous, current, mode)
    elif current.get('generation_protocol') == budget_eval.MODE or current['settings'].get('thinking_budget') is not None:
        current = budget_eval.validation_view(previous, current, mode)
    elif current.get('thinking', False):
        current = validation_view(previous, current, mode)
    elif previous.get('thinking', False):
        raise ValueError('Thinking 정책의 암묵적 모드 변경은 허용하지 않습니다')
    old_protocol = previous.get('input_protocol', 'legacy')
    new_protocol = current.get('input_protocol', 'legacy')
    transition = old_protocol != new_protocol
    if transition:
        if (mode != 'evaluate' or old_protocol != 'legacy' or new_protocol != PROTOCOL
                or previous['instruction'] != memo_instruction()
                or current['instruction'] != input_instruction()
                or current['settings'].get('input_protocol') != PROTOCOL):
            raise ValueError('허용되지 않은 입력 프로토콜 전환입니다')
        if previous['reward'] != current['reward']:
            raise ValueError('입력 프로토콜 비교는 같은 보상을 유지해야 합니다')
        for key in goal.EVAL_KEYS:
            if previous['settings'][key] != current['settings'][key]:
                raise ValueError(f'입력 프로토콜 비교의 평가 설정 불일치: {key}')
        if 'src/escape_input_protocol.py' not in current['source_sha256']:
            raise ValueError('입력 프로토콜 소스 기록이 없습니다')
    for key in ('model', 'revision', 'game', 'instruction', 'memo'):
        if key == 'instruction' and transition:
            continue
        if previous.get(key) != current[key]:
            raise ValueError(f'체크포인트 불일치: {key}')
    if previous['settings'].get('smoke') and not current['settings'].get('smoke'):
        raise ValueError('smoke 체크포인트를 본 실험으로 승격할 수 없습니다')
    protected = {'src/'+n for n in goal.SHARED_SOURCES}
    protected.update(('src/qwen35_9b_config.py', 'src/escape_ppo_resume.py',
                      'qwen35_env/pyproject.toml', 'qwen35_env/uv.lock'))
    protected.update(k for k in current['source_sha256'] if k.startswith('EscapeBench/'))
    if transition and previous['reward'].get('repeat_rule'):
        protected.add('src/escape_repeat_reward.py')
    if not transition and new_protocol == PROTOCOL:
        protected.add('src/escape_input_protocol.py')
    if mode == 'resume':
        if previous['reward'] != current['reward']:
            raise ValueError('보상이 다릅니다. 새 실험은 --init_policy 또는 원본 모델을 사용하세요')
        ignored = {'check', 'updates', 'log_dir', 'eval_turns', 'eval_seeds',
                   'resume', 'init_policy', 'eval_checkpoint', 'reset_episode_on_resume',
                   'reward_mode', 'repeat_penalty', 'repeat_threshold'}
        for key, value in previous['settings'].items():
            if key not in ignored and current['settings'].get(key) != value:
                raise ValueError(f'학습 설정 불일치: {key}')
        if previous['reward'].get('repeat_rule'):
            protected.add('src/escape_repeat_reward.py')
    for key in protected:
        if previous['source_sha256'].get(key) != current['source_sha256'].get(key) or key not in current['source_sha256']:
            raise ValueError(f'공통 소스 불일치: {key}')


def read_checkpoint(path, current, mode, reset_episode=False):
    path = Path(path).resolve(strict=True)
    previous = json.loads((path.parent/'manifest.json').read_text())
    validate_parent(previous, current, mode)
    config = json.loads((path/'adapter_config.json').read_text())
    if (config['r'] != current['settings']['lora_rank'] or config['lora_alpha'] != 2*config['r']
            or config['lora_dropout'] != 0 or config['bias'] != 'none'):
        raise ValueError('LoRA 구조가 다릅니다')
    if current['settings']['lora_rank']==8 and set(config['target_modules']) != set(goal.trainer.LORA_TARGETS):
        raise ValueError('9B LoRA 대상 모듈이 다릅니다')
    files = [path.parent/'manifest.json', path/'adapter_config.json', path/'adapter_model.safetensors']
    state, info = None, dict(mode=mode, checkpoint=str(path), parent_run=str(path.parent),
        completed_updates=0, completed_train_turns=0, next_episode_id=0,
        exact_environment_resume=False)
    if previous.get('input_protocol', 'legacy') != current.get('input_protocol', 'legacy'):
        info['interface_change'] = dict(from_protocol='legacy', to_protocol=PROTOCOL,
            parent_instruction=previous['instruction'], instruction=current['instruction'],
            scope='input 문자열 표기 및 해당 안내만 변경; 같은 정책/평가 설정/보상')
    if current.get('thinking', False):
        info['thinking_change'] = dict(before=False, after=True,
            instruction=current['instruction'],
            settings={key:dict(before=previous['settings'][key], after=current['settings'][key])
                      for key in ('max_new_tokens','context_limit','eval_turns')})
        if 'interface_change' in info:
            info['interface_change']['scope'] = 'input 정규화 및 Thinking 안내; thinking_change에 출력/문맥/진단 길이 기록'
    if current['settings'].get('concise_thinking'):
        info['reasoning_prompt'] = (structured_eval.MODE if current['settings'].get('structured_prompt')
                                    else concise_eval.MODE)
    if current.get('generation_protocol') == adaptive_eval.MODE:
        info['thinking_change']['after'] = 'adaptive'
        info['generation_change'] = current['adaptive_reasoning']
        info['instruction_by_mode'] = current['instruction_by_mode']
    if current.get('generation_protocol') == budget_eval.MODE:
        info['generation_change'] = dict(protocol=budget_eval.MODE, thinking_budget=256, action_budget=64,
            forced_boundary_logged=True, final_truncation_rejected=True, training_allowed=False)
    if mode == 'resume':
        state_path = path/'training_state.pt'
        state = torch.load(state_path, map_location='cpu', weights_only=True)
        required = {'value_head','optimizer','update','completed_train_turns','next_episode_id',
                    'torch_rng','cuda_rng','random_rng'}
        if not required.issubset(state):
            raise ValueError('저장된 학습 상태가 불완전합니다')
        completed = state['update']+1
        if completed < 1 or path.name != f'checkpoint_{completed:03d}':
            raise ValueError('체크포인트 번호가 학습 상태와 다릅니다')
        rollout = path.parent/f'rollout_{completed:03d}.pt'
        samples = torch.load(rollout, map_location='cpu', weights_only=True)
        if len(samples) != previous['settings']['rollout_turns']:
            raise ValueError('rollout 길이가 다릅니다')
        last = samples[-1]
        terminal, truncated = bool(last['terminal']), bool(last.get('truncated'))
        if terminal and truncated:
            raise ValueError('rollout 종료 판정이 모순입니다')
        if truncated and 'timeout_value' not in last:
            raise ValueError('시간 제한 bootstrap 값이 없습니다')
        if truncated and not last.get('segment_truncated') and last['episode_turn']+1 != previous['settings']['episode_turns']:
            raise ValueError('에피소드 종료 턴이 다릅니다')
        if last.get('segment_truncated') and (not truncated or not previous['settings']['segment_reset_end']
                or completed != previous.get('initial_updates',0)+previous['settings']['updates']):
            raise ValueError('학습 구간 종료 위치가 설정과 다릅니다')
        boundary = terminal or truncated
        if not boundary and not reset_episode:
            raise ValueError('게임 상태 없는 중간 체크포인트입니다. --reset_episode_on_resume를 명시하세요')
        turns = state['completed_train_turns']
        if turns != completed*previous['settings']['rollout_turns'] or state['next_episode_id'] != last['episode_id']+1:
            raise ValueError('누적 학습/에피소드 카운터가 다릅니다')
        info.update(completed_updates=completed, completed_train_turns=turns,
            next_episode_id=state['next_episode_id'],
            recovery='episode_boundary' if boundary else 'explicit_episode_reset',
            discarded_game_turns=0 if boundary else last['episode_turn']+1)
        files += [state_path, rollout]
    info['sha256'] = {str(f.relative_to(path.parent)): goal.sha256(f) for f in files}
    return state, info
