from __future__ import annotations

from dataclasses import dataclass, field


@dataclass
class TrainingMetrics:
    episode_rewards: list[float] = field(default_factory=list)
    episode_steps: list[int] = field(default_factory=list)
    success_flags: list[bool] = field(default_factory=list)
    epsilon_history: list[float] = field(default_factory=list)

    def record(self, reward: float, steps: int, success: bool, epsilon: float | None = None) -> None:
        self.episode_rewards.append(reward)
        self.episode_steps.append(steps)
        self.success_flags.append(success)
        if epsilon is not None:
            self.epsilon_history.append(epsilon)

    def rolling_success(self, window: int = 20) -> float:
        if not self.success_flags:
            return 0.0
        recent = self.success_flags[-window:]
        return sum(recent) / len(recent)

    def to_dict(self) -> dict:
        return {
            "episode_rewards": self.episode_rewards,
            "episode_steps": self.episode_steps,
            "success_flags": self.success_flags,
            "epsilon_history": self.epsilon_history,
        }

    @classmethod
    def from_dict(cls, data: dict) -> "TrainingMetrics":
        return cls(
            episode_rewards=list(data.get("episode_rewards", [])),
            episode_steps=list(data.get("episode_steps", [])),
            success_flags=list(data.get("success_flags", [])),
            epsilon_history=list(data.get("epsilon_history", [])),
        )
