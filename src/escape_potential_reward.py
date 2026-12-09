"""기존 실행기를 보존하는 탈출/잠재함수/행동 비용 보상."""
from dataclasses import asdict, dataclass
import math

from play_escape_qwen35_9b_batch_scenarios import ScenarioBranch, base


@dataclass(frozen=True)
class PotentialRewardConfig:
    gamma: float = .9998
    potential_scale: float = 5.
    escape: float = 10.
    step_cost: float = .001
    repeat_cost: float = .001

    def __post_init__(self):
        if not all(math.isfinite(v) for v in asdict(self).values()):
            raise ValueError('보상 설정은 유한해야 합니다')
        if not 0 < self.gamma <= 1 or min(self.potential_scale, self.escape,
                                         self.step_cost, self.repeat_cost) < 0:
            raise ValueError('할인율/보상 크기를 확인하세요')


def reward_transition(before, after, total, terminal, repeat, config):
    """수집 중단은 terminal이 아니다. 실제 종료에서만 다음 potential을 0으로 둔다."""
    if total <= 0 or not 0 <= before <= after <= total:
        raise ValueError('중복 없는 주요 단계 범위를 확인하세요')
    phi_before = config.potential_scale * before / total
    phi_after = 0. if terminal else config.potential_scale * after / total
    components = dict(escape=config.escape if terminal else 0.,
                      potential=config.gamma * phi_after - phi_before,
                      step_cost=-config.step_cost,
                      repeat_no_effect=-config.repeat_cost if repeat else 0.)
    return dict(reward=sum(components.values()), reward_components=components,
                potential_before=phi_before, potential_after=phi_after,
                reward_protocol='escape_potential_step_repeat_v1')


class PotentialBranch(ScenarioBranch):
    """환경/힌트/기억의 기존 판정은 재사용하고 학습 보상만 별도로 기록한다."""
    def __init__(self, game, seed, template, reward_config=None):
        super().__init__(game, seed, template)
        self.reward_config = reward_config or PotentialRewardConfig()

    def commit(self, prepared, decoded, response, seconds, log=None):
        before = self.globals['count'].key_steps
        captured = []
        # 기존 memo 보상 검사와 힌트의 진행 판정은 기존 의미대로 실행한다.
        result = super().commit(prepared, decoded, response, seconds,
                                lambda event, **fields: captured.append((event, fields)))
        legacy_reward = result['reward']
        result['legacy_reward'] = legacy_reward
        result['legacy_reward_components'] = result['reward_components']
        result.update(reward_transition(before, result['key_steps'],
                      base.SCENARIOS[self.game_name][3], result['actual_escape'],
                      result['repeat_detected'], self.reward_config))
        self.episode.total_reward += result['reward'] - legacy_reward
        if log:
            if len(captured) != 1 or captured[0][0] != 'step':
                raise AssertionError('환경 행동 로그의 원자성을 확인하세요')
            log('step', **result)
        return result
