from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

from environments.base_env import BaseEnv, StepResult


@dataclass
class ContinuousConfig:
    room_size: float = 10.0
    dt: float = 0.02
    speed: float = 5.0
    step_penalty: float = 0.05
    goal_bonus: float = 15.0
    max_steps: int = 200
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
        self._delta = self.config.speed * self.config.dt
        self._room = float(self.config.room_size)
        self._gx0, self._gx1, self._gy0, self._gy1 = self.config.goal_zone
        self._obs = np.zeros(4, dtype=np.float32)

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
        self._obs[0] = self.x
        self._obs[1] = self.y
        self._obs[2] = self.vx
        self._obs[3] = self.vy
        return self._obs

    def _in_goal(self) -> bool:
        return self._gx0 <= self.x <= self._gx1 and self._gy0 <= self.y <= self._gy1

    def goal_potential(self, x: float | None = None, y: float | None = None) -> float:
        """Potential Φ = −distance to nearest point in the goal zone (Ng shaping)."""
        px = self.x if x is None else float(x)
        py = self.y if y is None else float(y)
        gx = min(max(px, self._gx0), self._gx1)
        gy = min(max(py, self._gy0), self._gy1)
        return -math.hypot(px - gx, py - gy)

    def shaped_reward(
        self,
        raw_reward: float,
        prev_xy: tuple[float, float],
        next_xy: tuple[float, float],
        gamma: float,
    ) -> float:
        """Potential-based shaping: r' = r + γ Φ(s') − Φ(s)."""
        # Scale Φ so progress toward the goal dominates the small step cost.
        scale = 2.0
        return (
            raw_reward
            + scale * (gamma * self.goal_potential(*next_xy) - self.goal_potential(*prev_xy))
        )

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
            },
        )

    def _apply_action(self, action: int) -> tuple[float, bool, bool]:
        """Fast in-place step used by the training loop."""
        self.steps += 1
        vx, vy = self.actions[action]
        self.vx, self.vy = vx, vy
        self.x = min(max(self.x + vx * self._delta, 0.0), self._room)
        self.y = min(max(self.y + vy * self._delta, 0.0), self._room)

        in_goal = self._in_goal()
        timed_out = self.steps >= self.config.max_steps
        done = in_goal or timed_out
        reward = -self.config.step_penalty
        success = False
        if in_goal:
            reward += self.config.goal_bonus
            success = True
        elif timed_out:
            reward -= 2.0
        return reward, done, success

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
