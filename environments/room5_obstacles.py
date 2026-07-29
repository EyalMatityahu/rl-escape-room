from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environments.base_env import StepResult
from environments.room4_continuous import ContinuousConfig, ContinuousEnv


@dataclass
class Obstacle:
    x: float
    y: float
    width: float = 0.5


@dataclass
class ObstacleConfig(ContinuousConfig):
    """Assignment Room 5: continuous FA + dynamic obstacles + limited vision."""

    obstacle_width: float = 0.5
    min_obstacles: int = 2
    max_obstacles: int = 4
    vision_range: float = 3.0
    collision_penalty: float = 3.0
    max_steps: int = 400  # longer horizon so the agent can reach the goal
    goal_bonus: float = 20.0


class ObstacleEnv(ContinuousEnv):
    """Room 4 dynamics + resampled obstacles and partial observability."""

    def __init__(self, config: ObstacleConfig | None = None):
        self.obstacle_config = config or ObstacleConfig()
        super().__init__(self.obstacle_config)
        self.obstacles: list[Obstacle] = []
        self._obs7 = np.zeros(7, dtype=np.float32)

    def reset(self, seed: int | None = None) -> np.ndarray:
        super().reset(seed=seed)
        self.obstacles = self._sample_obstacles()
        return self._observation()

    def _sample_obstacles(self) -> list[Obstacle]:
        """Dynamic count + positions; keep a clear corridor toward the goal."""
        cfg = self.obstacle_config
        count = int(self.rng.integers(cfg.min_obstacles, cfg.max_obstacles + 1))
        obstacles: list[Obstacle] = []
        xmin, xmax, ymin, ymax = cfg.goal_zone
        goal_cx = 0.5 * (xmin + xmax)
        goal_cy = 0.5 * (ymin + ymax)

        for _ in range(count):
            for _attempt in range(100):
                x = float(self.rng.uniform(1.0, cfg.room_size - 1.0))
                y = float(self.rng.uniform(1.0, cfg.room_size - 1.0))
                # Keep clear of start and goal zone
                if abs(x - self.x) < 1.5 and abs(y - self.y) < 1.5:
                    continue
                if xmin - 0.8 <= x <= xmax + 0.8 and ymin - 0.8 <= y <= ymax + 0.8:
                    continue
                # Keep a diagonal corridor from start → goal (so a path always exists)
                if self._blocks_corridor(x, y, self.x, self.y, goal_cx, goal_cy, clearance=0.9):
                    continue
                if any(
                    abs(x - o.x) < cfg.obstacle_width * 1.5
                    and abs(y - o.y) < cfg.obstacle_width * 1.5
                    for o in obstacles
                ):
                    continue
                obstacles.append(Obstacle(x=x, y=y, width=cfg.obstacle_width))
                break
        return obstacles

    @staticmethod
    def _blocks_corridor(
        ox: float,
        oy: float,
        x0: float,
        y0: float,
        x1: float,
        y1: float,
        clearance: float,
    ) -> bool:
        """True if obstacle center is too close to the start→goal line segment."""
        dx, dy = x1 - x0, y1 - y0
        length2 = dx * dx + dy * dy
        if length2 < 1e-9:
            return False
        t = max(0.0, min(1.0, ((ox - x0) * dx + (oy - y0) * dy) / length2))
        px, py = x0 + t * dx, y0 + t * dy
        return (ox - px) ** 2 + (oy - py) ** 2 <= clearance * clearance

    def _collides(self) -> bool:
        half = self.obstacle_config.obstacle_width / 2
        for obstacle in self.obstacles:
            if abs(self.x - obstacle.x) <= half and abs(self.y - obstacle.y) <= half:
                return True
        return False

    def _visible_obstacles(self) -> list[Obstacle]:
        vr = self.obstacle_config.vision_range
        return [
            o
            for o in self.obstacles
            if np.hypot(o.x - self.x, o.y - self.y) <= vr
        ]

    def _observation(self) -> np.ndarray:
        """(x, y, vx, vy, dx_n, dy_n, count_n) with compact normalized features.

        Relative obstacle features are scaled into roughly [-1, 1] / [0, 1] so
        tile coding stays tractable (unlike raw meter offsets over ±10).
        """
        self._obs7[0] = self.x
        self._obs7[1] = self.y
        self._obs7[2] = self.vx
        self._obs7[3] = self.vy
        visible = self._visible_obstacles()
        vr = max(1e-6, float(self.obstacle_config.vision_range))
        if not visible:
            self._obs7[4] = 0.0
            self._obs7[5] = 0.0
            self._obs7[6] = 0.0
        else:
            nearest = min(visible, key=lambda o: np.hypot(o.x - self.x, o.y - self.y))
            self._obs7[4] = float(np.clip((nearest.x - self.x) / vr, -1.0, 1.0))
            self._obs7[5] = float(np.clip((nearest.y - self.y) / vr, -1.0, 1.0))
            self._obs7[6] = float(len(visible)) / float(self.obstacle_config.max_obstacles)
        return self._obs7

    def shaped_reward(
        self,
        raw_reward: float,
        prev_xy: tuple[float, float],
        next_xy: tuple[float, float],
        gamma: float,
    ) -> float:
        """Stronger goal shaping than Room 4 — obstacles make credit assignment harder."""
        scale = 3.0
        return (
            raw_reward
            + scale * (gamma * self.goal_potential(*next_xy) - self.goal_potential(*prev_xy))
        )

    def _apply_action(self, action: int) -> tuple[float, bool, bool]:
        """Move, then soft-collide: bounce back + penalty (episode continues)."""
        prev_x, prev_y = self.x, self.y
        reward, done, success = super()._apply_action(action)
        self._hit_obstacle = False
        if self._collides():
            self.x, self.y = prev_x, prev_y
            self._hit_obstacle = True
            success = False
            reward = -self.config.step_penalty - self.obstacle_config.collision_penalty
            done = self.steps >= self.config.max_steps
            if done:
                reward -= 2.0
        return reward, done, success

    def step(self, action: int) -> StepResult:
        reward, done, success = self._apply_action(action)
        return StepResult(
            observation=self._observation().copy(),
            reward=reward,
            done=done,
            info={
                "pos": (self.x, self.y),
                "velocity": (self.vx, self.vy),
                "success": success,
                "steps": self.steps,
                "collision": bool(getattr(self, "_hit_obstacle", False)),
                "visible_obstacles": [(o.x, o.y) for o in self._visible_obstacles()],
                "obstacles": [(o.x, o.y, o.width) for o in self.obstacles],
            },
        )

    def obstacle_snapshot(self) -> list[tuple[float, float, float]]:
        return [(o.x, o.y, o.width) for o in self.obstacles]

    def render_array(self) -> dict:
        data = super().render_array()
        data["obstacles"] = self.obstacle_snapshot()
        data["vision_range"] = self.obstacle_config.vision_range
        return data


def create_room5(vision_range: float | None = None) -> ObstacleEnv:
    cfg = ObstacleConfig()
    if vision_range is not None:
        cfg.vision_range = float(vision_range)
    return ObstacleEnv(cfg)
