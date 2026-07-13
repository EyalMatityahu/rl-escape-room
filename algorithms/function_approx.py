from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FAConfig:
    alpha: float = 0.05
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.995
    num_tilings: int = 8
    tile_width: float = 1.0


class TileCoder:
    """Coarse tile coding for continuous states."""

    def __init__(self, dims: list[tuple[float, float]], num_tilings: int = 8, tile_width: float = 1.0):
        self.dims = dims
        self.num_tilings = num_tilings
        self.tile_width = tile_width
        self.offsets = [i * (tile_width / num_tilings) for i in range(num_tilings)]
        self.n_features = num_tilings * int(np.prod([max(1, int((hi - lo) / tile_width) + 2) for lo, hi in dims]))

    def encode(self, state: np.ndarray) -> np.ndarray:
        features = np.zeros(self.n_features, dtype=float)
        for t in range(self.num_tilings):
            index_base = t * (self.n_features // self.num_tilings)
            idx = 0
            for i, (lo, hi) in enumerate(self.dims):
                span = max(hi - lo, 1e-6)
                norm = (float(state[i]) - lo) / span
                tile = int((norm * (hi - lo) + self.offsets[t]) / self.tile_width)
                idx = idx * 97 + tile
            feature_index = index_base + (idx % (self.n_features // self.num_tilings))
            features[feature_index] = 1.0
        return features


class LinearFAQLearner:
    def __init__(self, n_actions: int, dims: list[tuple[float, float]], config: FAConfig | None = None):
        self.n_actions = n_actions
        self.config = config or FAConfig()
        self.encoder = TileCoder(dims, self.config.num_tilings, self.config.tile_width)
        self.weights = np.zeros((n_actions, self.encoder.n_features), dtype=float)
        self.epsilon = self.config.epsilon_start
        self.rng = np.random.default_rng()

    def q_values(self, state: np.ndarray) -> np.ndarray:
        features = self.encoder.encode(state)
        return self.weights @ features

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            return int(self.rng.integers(self.n_actions))
        return int(np.argmax(self.q_values(state)))

    def update(self, state: np.ndarray, action: int, reward: float, next_state: np.ndarray, done: bool) -> None:
        features = self.encoder.encode(state)
        q_value = float(self.weights[action] @ features)
        next_q = 0.0 if done else float(np.max(self.q_values(next_state)))
        td_error = reward + self.config.gamma * next_q - q_value
        self.weights[action] += self.config.alpha * td_error * features

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)
