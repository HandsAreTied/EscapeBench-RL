"""환경 변화 없는 순환 이동만 감점한다. 원본 보상과 환경은 그대로 둔다."""

from collections import deque
import hashlib
import json

from escape_rewards import RewardTracker, runner


def world_signature(game):
    # 위치·턴·action_cache는 제외한다. 부분 적용으로 wait_for가 바뀌는 경우도 포함한다.
    # 이 내부 상태는 보상 판정용이며 프롬프트로 전달하지 않는다.
    def entity(obj):
        return (obj.current_state, obj.visible, getattr(obj, 'interactable', None),
                obj.states[obj.current_state])
    state = dict(
        scenes={name: dict(visible=scene.visible,
                          items={n: entity(w['item']) for n, w in scene.items.items()},
                          tools={n: entity(w['tool']) for n, w in scene.tools.items()})
                for name, scene in game.scenes.items()},
        bag={name: entity(tool) for name, tool in runner.global_vars.bag.tools.items()})
    return hashlib.sha256(json.dumps(state, sort_keys=True).encode()).hexdigest()


class LoopRewardTracker(RewardTracker):
    def __init__(self, game, penalty=-.02, window=12, visit_threshold=3):
        super().__init__(game)
        if not -.05 <= penalty <= 0 or window < 3 or not 2 <= visit_threshold <= window:
            raise ValueError('순환 이동 감점 설정을 확인하세요')
        self.penalty, self.window, self.visit_threshold = penalty, window, visit_threshold
        self.turn = 0
        self.signature = world_signature(game)
        self.seen_scenes = {game.current_scene}
        self.arrivals = deque([(0, game.current_scene)])
        self.loop_count = 0

    def score(self, game, result):
        scored = super().score(game, result)
        self.turn += 1
        signature = world_signature(game)
        changed = signature != self.signature
        progressed = bool(scored['new_tools'] or scored['new_progress_count'] or scored['actual_escape'])
        new_scene = game.current_scene not in self.seen_scenes
        self.seen_scenes.add(game.current_scene)
        self.signature = signature
        # 새 장소 탐색·도구 획득 뒤의 재방문은 새 탐색 구간으로 처리한다.
        if changed or progressed or new_scene:
            self.arrivals.clear()
            self.arrivals.append((self.turn, game.current_scene))
        while self.arrivals and self.arrivals[0][0] <= self.turn - self.window:
            self.arrivals.popleft()
        visits, loop = 0, False
        if result['action_outcome'] == 'move' and not (changed or progressed or new_scene):
            self.arrivals.append((self.turn, game.current_scene))
            visits = sum(scene == game.current_scene for _, scene in self.arrivals)
            loop = visits >= self.visit_threshold
        cost = self.penalty if loop else 0.
        scored['reward_components']['loop'] = cost
        scored['reward'] += cost
        scored.update(loop_detected=loop, loop_visits=visits, loop_state_changed=changed,
                      loop_new_scene=new_scene, loop_state_sha256=signature)
        self.loop_count += int(loop)
        return scored

    def settings(self):
        return dict(**super().settings(), loop_penalty=self.penalty, loop_window=self.window,
                    loop_visit_threshold=self.visit_threshold,
                    loop_rule='move_only; unchanged_world; recent_arrivals; reset_on_new_scene_or_progress')
