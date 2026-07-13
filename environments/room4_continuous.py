from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from environments.base_env import BaseEnv, StepResult


@dataclass
class ContinuousConfig:
    room_size: float = 10.0
    dt: float = 0.02
    speed: float = 5.0
    step_penalty: float = 0.05
    goal_bonus: float = 15.0
    max_steps: int = 500
    goal_zone: tuple[float, float, float, float] = (8.5, 10.0, 8.5, 10.0)
    start_state: tuple[float, float, int, int] = (1.0, 1.0, 0, 0)


VELOCITY_OPTIONS = [-1, 0, 1]


class ContinuousEnv(BaseEnv):
    """Continuous 10x10m room with discrete velocity actions."""

    def __init__(self, config: ContinuousConfig | None = None):
        self.config = config or ContinuousConfig()
        self.actions = [
            (vx, vy)
            for vx in VELOCITY_OPTIONS
            for vy in VELOCITY_OPTIONS
        ]
        self.x, self.y, self.vx, self.vy = self.config.start_state
        self.steps = 0
        self.rng = np.random.default_rng()

    @property
    def action_size(self) -> int:
        return len(self.actions)

    def reset(self, seed: int | None = None) -> np.ndarray:
        if seed is not None:
            self.rng = np.random.default_rng(seed)
        self.x, self.y, self.vx, self.vy = self.config.start_state
        self.steps = 0
        return self._observation()

    def _observation(self) -> np.ndarray:
        return np.array([self.x, self.y, self.vx, self.vy], dtype=np.float32)

    def _in_goal(self) -> bool:
        xmin, xmax, ymin, ymax = self.config.goal_zone
        return xmin <= self.x <= xmax and ymin <= self.y <= ymax

    def step(self, action: int) -> StepResult:
        self.steps += 1
        vx, vy = self.actions[action]
        self.vx, self.vy = vx, vy
        delta = self.config.speed * self.config.dt
        self.x = np.clip(self.x + vx * delta, 0.0, self.config.room_size)
        self.y = np.clip(self.y + vy * delta, 0.0, self.config.room_size)

        done = self._in_goal() or self.steps >= self.config.max_steps
        reward = -self.config.step_penalty
        success = False
        if self._in_goal():
            reward += self.config.goal_bonus
            success = True
        elif self.steps >= self.config.max_steps:
            reward -= 2.0

        return StepResult(
            observation=self._observation(),
            reward=reward,
            done=done,
            info={"pos": (self.x, self.y), "velocity": (self.vx, self.vy), "success": success, "steps": self.steps},
        )

    def render_array(self) -> dict:
        return {
            "x": self.x,
            "y": self.y,
            "vx": self.vx,
            "vy": self.vy,
            "goal_zone": self.config.goal_zone,
            "room_size": self.config.room_size,
        }

    def render_figure(self):
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_xlim(0, self.config.room_size)
        ax.set_ylim(0, self.config.room_size)
        ax.set_aspect("equal")
        xmin, xmax, ymin, ymax = self.config.goal_zone
        goal = patches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="#7bd389", alpha=0.5)
        ax.add_patch(goal)
        ax.plot(self.x, self.y, "o", color="#ff6b6b", markersize=10)
        ax.set_title("Continuous Room")
        fig.tight_layout()
        return fig


def create_room4() -> ContinuousEnv:
    return ContinuousEnv()
