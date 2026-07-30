from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class TabularConfig:
    alpha: float = 0.1
    gamma: float = 0.99
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995


class _BaseTabularAgent:
    def __init__(self, n_states: int, n_actions: int, config: TabularConfig | None = None):
        self.n_states = n_states
        self.n_actions = n_actions
        self.config = config or TabularConfig()
        self.q_table = np.zeros((n_states, n_actions), dtype=float)
        self.epsilon = self.config.epsilon_start
        self.rng = np.random.default_rng()

    def select_action(self, state: int, greedy: bool = False, env=None) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        if env is not None:
            pos = env.pos_from_observation(state)
            return env.best_action_avoiding_noop(pos, self.q_table[state])
        return int(np.argmax(self.q_table[state]))

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)

    def greedy_policy(self, env=None) -> np.ndarray:
        if env is None:
            return np.argmax(self.q_table, axis=1)
        policy = np.zeros(self.n_states, dtype=int)
        for s in range(self.n_states):
            pos = env.pos_from_observation(s)
            policy[s] = env.best_action_avoiding_noop(pos, self.q_table[s])
        return policy


class SARSAAgent(_BaseTabularAgent):
    def td_target(
        self,
        reward: float,
        next_state: int,
        next_action: int | None,
        done: bool,
    ) -> float:
        """On-policy target: r + γ Q(s', a'), using the action actually chosen next.

        Terminal transitions carry no bootstrap term, so `next_action` may be None.
        """
        if done:
            return float(reward)
        if next_action is None:
            raise ValueError("next_action is required for a non-terminal SARSA update")
        return float(reward) + self.config.gamma * float(self.q_table[next_state, next_action])

    def update(
        self,
        state: int,
        action: int,
        reward: float,
        next_state: int,
        next_action: int | None,
        done: bool,
    ) -> None:
        target = self.td_target(reward, next_state, next_action, done)
        self.q_table[state, action] += self.config.alpha * (target - self.q_table[state, action])


class QLearningAgent(_BaseTabularAgent):
    def update(self, state: int, action: int, reward: float, next_state: int, done: bool) -> None:
        target = reward
        if not done:
            target += self.config.gamma * np.max(self.q_table[next_state])
        self.q_table[state, action] += self.config.alpha * (target - self.q_table[state, action])
