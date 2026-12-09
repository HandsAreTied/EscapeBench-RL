"""원본 환경을 바꾸지 않고 실제 진전과 최초 보상을 계산한다."""

from dataclasses import asdict, dataclass

import play_escape_deepseek as runner


@dataclass(frozen=True)
class RewardConfig:
    tool: float = 0.1
    progress: float = 0.2
    escape: float = 10.0
    invalid: float = -0.05


def actual_escape(game):
    """game1-1-easy의 출구 상태를 검사한다. 출력 문자열은 사용하지 않는다."""
    return not game.scenes['living room'].items['right door to the exit']['item'].interactable


class RewardTracker:
    def __init__(self, game, config=None):
        self.config = config or RewardConfig()
        self.tools = set(runner.global_vars.bag.tools)
        self.transitions = set(runner.global_vars.completed_acts)
        self.crafts = self.craft_states()
        self.escaped = actual_escape(game)

    @staticmethod
    def craft_states():
        return {(name, tool.current_state, tuple(tool.current_wait_for()))
                for name, tool in runner.global_vars.bag.tools.items()}

    def score(self, game, result):
        current_tools = set(runner.global_vars.bag.tools)
        current_transitions = set(runner.global_vars.completed_acts)
        current_crafts = self.craft_states()
        new_tools = current_tools - self.tools
        new_transitions = current_transitions - self.transitions
        # 수집 자체를 조합 진전으로 중복 계산하지 않는다.
        new_crafts = set()
        if runner.global_vars.count.craft_tool_now:
            new_crafts = {state for state in current_crafts - self.crafts
                          if state[0] in self.tools}
        escaped = actual_escape(game)
        components = {
            'tool': len(new_tools) * self.config.tool,
            'progress': (len(new_transitions) + len(new_crafts)) * self.config.progress,
            'escape': self.config.escape if escaped and not self.escaped else 0.0,
            'invalid': self.config.invalid if result['error_type'] in
                       ('format_error', 'target_error', 'engine_error') else 0.0,
        }
        self.tools.update(current_tools)
        self.transitions.update(current_transitions)
        self.crafts.update(current_crafts)
        self.escaped |= escaped
        return dict(reward=sum(components.values()), reward_components=components,
                    actual_escape=escaped, new_tools=sorted(new_tools),
                    new_progress_count=len(new_transitions) + len(new_crafts))

    def settings(self):
        return asdict(self.config)
