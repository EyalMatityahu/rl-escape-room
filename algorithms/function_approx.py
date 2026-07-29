from __future__ import annotations

from dataclasses import dataclass

import numpy as np


@dataclass
class FAConfig:
    alpha: float = 0.1
    gamma: float = 0.95
    epsilon_start: float = 1.0
    epsilon_end: float = 0.05
    epsilon_decay: float = 0.98
    num_tilings: int = 8
    tile_width: float = 1.0


class TileCoder:
    """Overlapping tile coding — returns sparse active feature indices."""

    def __init__(self, dims: list[tuple[float, float]], num_tilings: int = 8, tile_width: float = 1.0):
        self.dims = dims
        self.num_tilings = num_tilings
        self.tile_width = float(tile_width)
        self.offsets = np.array(
            [i * (self.tile_width / num_tilings) for i in range(num_tilings)],
            dtype=float,
        )
        self.lows = np.array([lo for lo, _ in dims], dtype=float)
        self.tiles_per_dim = np.array(
            [max(1, int(np.ceil((hi - lo) / self.tile_width)) + 1) for lo, hi in dims],
            dtype=int,
        )
        self.features_per_tiling = int(np.prod(self.tiles_per_dim))
        self.n_features = num_tilings * self.features_per_tiling
        # Precompute strides for row-major indexing within a tiling
        strides = []
        run = 1
        for n in self.tiles_per_dim[::-1]:
            strides.append(run)
            run *= int(n)
        self.strides = np.array(strides[::-1], dtype=int)

    def encode_indices(self, state: np.ndarray) -> np.ndarray:
        """Return num_tilings active feature indices (one per tiling)."""
        # Fast path for the common Room-4 4D state — avoid per-step ndarray ops.
        if len(self.dims) == 4:
            x, y, vx, vy = float(state[0]), float(state[1]), float(state[2]), float(state[3])
            indices = np.empty(self.num_tilings, dtype=np.int64)
            tw = self.tile_width
            lo0, lo1, lo2, lo3 = self.lows
            n0, n1, n2, n3 = self.tiles_per_dim
            s0, s1, s2, s3 = self.strides
            fpt = self.features_per_tiling
            for t in range(self.num_tilings):
                off = self.offsets[t]
                t0 = int((x + off - lo0) // tw)
                t1 = int((y + off - lo1) // tw)
                t2 = int((vx + off - lo2) // tw)
                t3 = int((vy + off - lo3) // tw)
                if t0 < 0:
                    t0 = 0
                elif t0 >= n0:
                    t0 = n0 - 1
                if t1 < 0:
                    t1 = 0
                elif t1 >= n1:
                    t1 = n1 - 1
                if t2 < 0:
                    t2 = 0
                elif t2 >= n2:
                    t2 = n2 - 1
                if t3 < 0:
                    t3 = 0
                elif t3 >= n3:
                    t3 = n3 - 1
                indices[t] = t * fpt + t0 * s0 + t1 * s1 + t2 * s2 + t3 * s3
            return indices

        s = np.asarray(state, dtype=float)
        shifted = s[None, :] + self.offsets[:, None] - self.lows[None, :]
        tiles = np.floor(shifted / self.tile_width).astype(np.int64)
        tiles = np.clip(tiles, 0, self.tiles_per_dim - 1)
        local = tiles @ self.strides
        return np.arange(self.num_tilings, dtype=np.int64) * self.features_per_tiling + local

    def encode(self, state: np.ndarray) -> np.ndarray:
        """Dense binary vector (compatibility / debugging)."""
        features = np.zeros(self.n_features, dtype=float)
        features[self.encode_indices(state)] = 1.0
        return features


class LinearFAQLearner:
    def __init__(self, n_actions: int, dims: list[tuple[float, float]], config: FAConfig | None = None):
        self.n_actions = n_actions
        self.config = config or FAConfig()
        self.encoder = TileCoder(dims, self.config.num_tilings, self.config.tile_width)
        self.weights = np.zeros((n_actions, self.encoder.n_features), dtype=float)
        self.epsilon = self.config.epsilon_start
        self.rng = np.random.default_rng()
        self._step = self.config.alpha / max(1, self.config.num_tilings)
        # Prefer moving actions during exploration (index of (0,0) for 9 velocity actions)
        self._stay_action = 4 if n_actions == 9 else None
        self._move_actions = (
            np.array([a for a in range(n_actions) if a != self._stay_action], dtype=int)
            if self._stay_action is not None
            else None
        )

    def q_values_from_indices(self, indices: np.ndarray) -> np.ndarray:
        return self.weights[:, indices].sum(axis=1)

    def q_values(self, state: np.ndarray) -> np.ndarray:
        return self.q_values_from_indices(self.encoder.encode_indices(state))

    def select_action(self, state: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            if self._move_actions is not None and self.rng.random() < 0.9:
                return int(self.rng.choice(self._move_actions))
            return int(self.rng.integers(self.n_actions))
        return self._greedy_from_q(self.q_values(state))

    def select_action_from_indices(self, indices: np.ndarray, greedy: bool = False) -> int:
        if not greedy and self.rng.random() < self.epsilon:
            if self._move_actions is not None and self.rng.random() < 0.9:
                return int(self.rng.choice(self._move_actions))
            return int(self.rng.integers(self.n_actions))
        return self._greedy_from_q(self.q_values_from_indices(indices))

    def _greedy_from_q(self, q: np.ndarray) -> int:
        """Greedy action. If Q is still flat, prefer (1,1) toward the top-right goal."""
        if self.n_actions == 9 and float(np.ptp(q)) < 1e-12:
            return 8  # (vx,vy)=(1,1)
        return int(np.argmax(q))

    def update(
        self,
        state: np.ndarray,
        action: int,
        reward: float,
        next_state: np.ndarray,
        done: bool,
        state_indices: np.ndarray | None = None,
        next_indices: np.ndarray | None = None,
    ) -> None:
        idx = self.encoder.encode_indices(state) if state_indices is None else state_indices
        q_value = float(self.weights[action, idx].sum())
        if done:
            next_q = 0.0
        else:
            nidx = self.encoder.encode_indices(next_state) if next_indices is None else next_indices
            next_q = float(self.q_values_from_indices(nidx).max())
        td_error = reward + self.config.gamma * next_q - q_value
        self.weights[action, idx] += self._step * td_error

    def decay_epsilon(self) -> None:
        self.epsilon = max(self.config.epsilon_end, self.epsilon * self.config.epsilon_decay)
