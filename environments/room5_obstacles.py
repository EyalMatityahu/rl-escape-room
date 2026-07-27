from __future__ import annotations

from dataclasses import dataclass, field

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
    obstacle_width: float = 0.5
    min_obstacles: int = 3
    max_obstacles: int = 6
    vision_range: float = 3.0
    collision_penalty: float = 8.0


class ObstacleEnv(ContinuousEnv):
    """Continuous room with dynamic obstacles and limited vision."""

    def __init__(self, config: ObstacleConfig | None = None):
        self.obstacle_config = config or ObstacleConfig()
        super().__init__(self.obstacle_config)
        self.obstacles: list[Obstacle] = []

    def reset(self, seed: int | None = None) -> np.ndarray:
        obs = super().reset(seed=seed)
        self.obstacles = self._sample_obstacles()
        return self._observation()

    def _sample_obstacles(self) -> list[Obstacle]:
        count = int(self.rng.integers(self.obstacle_config.min_obstacles, self.obstacle_config.max_obstacles + 1))
        obstacles: list[Obstacle] = []
        xmin, xmax, ymin, ymax = self.obstacle_config.goal_zone
        for _ in range(count):
            for _attempt in range(50):
                x = float(self.rng.uniform(1.0, self.obstacle_config.room_size - 1.0))
                y = float(self.rng.uniform(1.0, self.obstacle_config.room_size - 1.0))
                # Keep clear of start and goal zone
                if abs(x - self.x) < 1.0 and abs(y - self.y) < 1.0:
                    continue
                if xmin - 0.5 <= x <= xmax + 0.5 and ymin - 0.5 <= y <= ymax + 0.5:
                    continue
                obstacles.append(Obstacle(x=x, y=y, width=self.obstacle_config.obstacle_width))
                break
        return obstacles

    def _collides(self) -> bool:
        for obstacle in self.obstacles:
            half = obstacle.width / 2
            if abs(self.x - obstacle.x) <= half and abs(self.y - obstacle.y) <= half:
                return True
        return False

    def _visible_obstacles(self) -> list[Obstacle]:
        visible = []
        for obstacle in self.obstacles:
            dist = np.hypot(obstacle.x - self.x, obstacle.y - self.y)
            if dist <= self.obstacle_config.vision_range:
                visible.append(obstacle)
        return visible

    def _observation(self) -> np.ndarray:
        base = super()._observation()
        visible = self._visible_obstacles()
        if not visible:
            rel = np.array([self.obstacle_config.vision_range, 0.0, 0.0], dtype=np.float32)
        else:
            nearest = min(visible, key=lambda o: np.hypot(o.x - self.x, o.y - self.y))
            rel = np.array(
                [nearest.x - self.x, nearest.y - self.y, float(len(visible))],
                dtype=np.float32,
            )
        return np.concatenate([base, rel])

    def step(self, action: int) -> StepResult:
        result = super().step(action)
        if self._collides():
            result.reward -= self.obstacle_config.collision_penalty
            result.done = True
            result.info["success"] = False
            result.info["collision"] = True
        result.observation = self._observation()
        result.info["visible_obstacles"] = [(o.x, o.y) for o in self._visible_obstacles()]
        result.info["obstacles"] = [(o.x, o.y) for o in self.obstacles]
        return result

    def render_array(self) -> dict:
        data = super().render_array()
        data["obstacles"] = [(o.x, o.y, o.width) for o in self.obstacles]
        data["vision_range"] = self.obstacle_config.vision_range
        return data

    def render_figure(self):
        import matplotlib.pyplot as plt
        import matplotlib.patches as patches

        fig, ax = plt.subplots(figsize=(5, 5))
        ax.set_xlim(0, self.obstacle_config.room_size)
        ax.set_ylim(0, self.obstacle_config.room_size)
        ax.set_aspect("equal")
        xmin, xmax, ymin, ymax = self.obstacle_config.goal_zone
        goal = patches.Rectangle((xmin, ymin), xmax - xmin, ymax - ymin, color="#7bd389", alpha=0.5)
        ax.add_patch(goal)
        for obstacle in self.obstacles:
            half = obstacle.width / 2
            rect = patches.Rectangle(
                (obstacle.x - half, obstacle.y - half),
                obstacle.width,
                obstacle.width,
                color="#333333",
                alpha=0.8,
            )
            ax.add_patch(rect)
        vision = patches.Circle((self.x, self.y), self.obstacle_config.vision_range, color="#9ad0f5", alpha=0.15)
        ax.add_patch(vision)
        ax.plot(self.x, self.y, "o", color="#ff6b6b", markersize=10)
        ax.set_title("Obstacle Room")
        fig.tight_layout()
        return fig


def create_room5() -> ObstacleEnv:
    return ObstacleEnv()
