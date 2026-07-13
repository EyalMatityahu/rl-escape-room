from __future__ import annotations

from dataclasses import dataclass
from enum import IntEnum
from typing import Callable

import numpy as np

from environments.base_env import BaseEnv, StepResult


class CellType(IntEnum):
    EMPTY = 0
    WALL = 1
    SLIPPERY = 2
    GOAL = 3
    START = 4
    TRAP = 5
    KEY = 6
    TELEPORT_A = 7
    TELEPORT_B = 8


ACTION_NAMES = ["UP", "RIGHT", "DOWN", "LEFT"]
ACTION_DELTAS = [(-1, 0), (0, 1), (1, 0), (0, -1)]
PERP_LEFT = [3, 0, 1, 2]
PERP_RIGHT = [1, 2, 3, 0]


@dataclass
class GridConfig:
    layout: list[str]
    step_penalty: float = 0.1
    goal_bonus: float = 10.0
    trap_penalty: float = 10.0
    max_steps: int = 200
    require_key: bool = False
    slippery_prob: float = 0.7
    enemy_path: list[tuple[int, int]] | None = None
    enemy_period: int = 4


class GridEnv(BaseEnv):
  """10x10 grid escape room with optional slippery cells, traps, keys, teleports, and patrol enemy."""

  def __init__(self, config: GridConfig):
      self.config = config
      self.layout = np.array([[ch for ch in row] for row in config.layout], dtype="U1")
      self.n_rows, self.n_cols = self.layout.shape
      if self.n_rows != 10 or self.n_cols != 10:
          raise ValueError("Grid rooms must be 10x10")

      self.char_to_type = {
          ".": CellType.EMPTY,
          "#": CellType.WALL,
          "S": CellType.SLIPPERY,
          "G": CellType.GOAL,
          "A": CellType.START,
          "T": CellType.TRAP,
          "K": CellType.KEY,
          "1": CellType.TELEPORT_A,
          "2": CellType.TELEPORT_B,
      }
      self.grid = np.vectorize(self.char_to_type.get)(self.layout)

      self.start_pos = self._find_cell(CellType.START)
      self.goal_pos = self._find_cell(CellType.GOAL)
      self.key_pos = self._find_cell(CellType.KEY) if config.require_key else None
      self.teleport_map = self._build_teleport_map()

      self.valid_states: list[tuple[int, int]] = []
      self.state_to_idx: dict[tuple[int, int], int] = {}
      for r in range(self.n_rows):
          for c in range(self.n_cols):
              if self.grid[r, c] != CellType.WALL:
                  self.state_to_idx[(r, c)] = len(self.valid_states)
                  self.valid_states.append((r, c))

      self.n_states = len(self.valid_states)
      self.agent_pos = self.start_pos
      self.has_key = not config.require_key
      self.steps = 0
      self.enemy_index = 0
      self.rng = np.random.default_rng()

  @property
  def action_size(self) -> int:
      return 4

  def _find_cell(self, cell_type: CellType) -> tuple[int, int] | None:
      positions = np.argwhere(self.grid == cell_type)
      if len(positions) == 0:
          return None
      r, c = positions[0]
      return int(r), int(c)

  def _build_teleport_map(self) -> dict[tuple[int, int], tuple[int, int]]:
      a = self._find_cell(CellType.TELEPORT_A)
      b = self._find_cell(CellType.TELEPORT_B)
      mapping: dict[tuple[int, int], tuple[int, int]] = {}
      if a and b:
          mapping[a] = b
          mapping[b] = a
      return mapping

  def reset(self, seed: int | None = None) -> int:
      if seed is not None:
          self.rng = np.random.default_rng(seed)
      self.agent_pos = self.start_pos
      self.has_key = not self.config.require_key
      self.steps = 0
      self.enemy_index = 0
      return self.state_to_idx[self.agent_pos]

  def _enemy_pos(self) -> tuple[int, int] | None:
      if not self.config.enemy_path:
          return None
      idx = (self.enemy_index // self.config.enemy_period) % len(self.config.enemy_path)
      return self.config.enemy_path[idx]

  def _cell_reward(self, pos: tuple[int, int], done: bool) -> float:
      cell = self.grid[pos]
      reward = -self.config.step_penalty
      if cell == CellType.TRAP:
          reward -= self.config.trap_penalty
      if done and pos == self.goal_pos:
          reward += self.config.goal_bonus
      return reward

  def _is_done(self, pos: tuple[int, int]) -> bool:
      if pos == self.goal_pos:
          return self.has_key or not self.config.require_key
      if self.grid[pos] == CellType.TRAP:
          return True
      if self.config.enemy_path and pos == self._enemy_pos():
          return True
      return False

  def _resolve_move(self, pos: tuple[int, int], action: int) -> tuple[int, int]:
      dr, dc = ACTION_DELTAS[action]
      nr, nc = pos[0] + dr, pos[1] + dc
      if not (0 <= nr < self.n_rows and 0 <= nc < self.n_cols):
          return pos
      if self.grid[nr, nc] == CellType.WALL:
          return pos
      new_pos = (nr, nc)
      if new_pos in self.teleport_map:
          new_pos = self.teleport_map[new_pos]
      return new_pos

  def _sample_slippery_action(self, action: int) -> int:
      roll = self.rng.random()
      if roll < self.config.slippery_prob:
          return action
      if roll < self.config.slippery_prob + (1 - self.config.slippery_prob) / 2:
          return PERP_LEFT[action]
      return PERP_RIGHT[action]

  def step(self, action: int) -> StepResult:
      self.steps += 1
      pos = self.agent_pos
      if self.grid[pos] == CellType.SLIPPERY:
          action = self._sample_slippery_action(action)

      new_pos = self._resolve_move(pos, action)
      if new_pos == self.key_pos:
          self.has_key = True

      done = self._is_done(new_pos)
      reward = self._cell_reward(new_pos, done)
      self.agent_pos = new_pos

      if self.config.enemy_path:
          self.enemy_index += 1

      truncated = self.steps >= self.config.max_steps
      if truncated and not done:
          done = True
          reward -= 1.0

      return StepResult(
          observation=self.state_to_idx[new_pos],
          reward=reward,
          done=done,
          info={
              "pos": new_pos,
              "steps": self.steps,
              "has_key": self.has_key,
              "enemy_pos": self._enemy_pos(),
              "success": new_pos == self.goal_pos and (self.has_key or not self.config.require_key),
          },
      )

  def dp_state_count(self) -> int:
      return self.n_states * 2 if self.config.require_key else self.n_states

  def encode_dp_state(self, pos_idx: int, has_key: bool) -> int:
      if not self.config.require_key:
          return pos_idx
      return pos_idx * 2 + int(has_key)

  def decode_dp_state(self, state_idx: int) -> tuple[int, bool]:
      if not self.config.require_key:
          return state_idx, True
      return state_idx // 2, bool(state_idx % 2)

  def build_transition_model(self) -> list[list[list[tuple[float, int, float, bool]]]]:
      """Known-model transitions for dynamic programming."""
      n_dp_states = self.dp_state_count()
      model: list[list[list[tuple[float, int, float, bool]]]] = [
          [[] for _ in range(self.action_size)] for _ in range(n_dp_states)
      ]

      for s_idx in range(n_dp_states):
          pos_idx, has_key = self.decode_dp_state(s_idx)
          pos = self.valid_states[pos_idx]
          for action in range(self.action_size):
              outcomes: dict[tuple[int, bool], tuple[float, float]] = {}
              cell = self.grid[pos]
              if cell == CellType.SLIPPERY:
                  slip = 1.0 - self.config.slippery_prob
                  action_options = [
                      (action, self.config.slippery_prob),
                      (PERP_LEFT[action], slip / 2),
                      (PERP_RIGHT[action], slip / 2),
                  ]
              else:
                  action_options = [(action, 1.0)]

              for act, prob in action_options:
                  next_pos = self._resolve_move(pos, act)
                  next_pos_idx = self.state_to_idx[next_pos]
                  next_has_key = has_key or (next_pos == self.key_pos) or not self.config.require_key
                  done = next_pos == self.goal_pos and next_has_key
                  if self.grid[next_pos] == CellType.TRAP:
                      done = True
                  reward = -self.config.step_penalty
                  if self.grid[next_pos] == CellType.TRAP:
                      reward -= self.config.trap_penalty
                  if done and next_pos == self.goal_pos:
                      reward += self.config.goal_bonus
                  next_state = self.encode_dp_state(next_pos_idx, next_has_key)
                  key = (next_state, done)
                  if key in outcomes:
                      p, r = outcomes[key]
                      outcomes[key] = (p + prob, r)
                  else:
                      outcomes[key] = (prob, reward)

              model[s_idx][action] = [
                  (p, ns, r, d) for (ns, d), (p, r) in outcomes.items()
              ]
      return model

  def apply_policy(self, policy: np.ndarray, seed: int | None = None, max_steps: int | None = None) -> dict:
      state = self.reset(seed=seed)
      trajectory = [self.agent_pos]
      total_reward = 0.0
      limit = max_steps or self.config.max_steps
      done = False
      last_info = {"success": False}
      while not done and self.steps < limit:
          if self.config.require_key and policy.shape[0] == self.dp_state_count():
              dp_state = self.encode_dp_state(state, self.has_key)
              action = int(policy[dp_state])
          else:
              action = int(policy[state])
          result = self.step(action)
          state = result.observation
          total_reward += result.reward
          trajectory.append(self.agent_pos)
          done = result.done
          last_info = result.info
      return {
          "trajectory": trajectory,
          "total_reward": total_reward,
          "steps": self.steps,
          "success": last_info.get("success", False),
      }

  def render_array(self) -> np.ndarray:
      display = self.grid.copy().astype(object)
      enemy = self._enemy_pos()
      if enemy is not None:
          display[enemy] = "E"
      display[self.agent_pos] = "P"
      if self.key_pos and self.has_key:
          display[self.key_pos] = "."
      return display

  def render_figure(self):
      import matplotlib.pyplot as plt
      from matplotlib import colors

      cmap = colors.ListedColormap(
          ["#f5f5f5", "#333333", "#9ad0f5", "#7bd389", "#ffcc66", "#ff6b6b", "#c9a0ff", "#f4a261", "#2a9d8f"]
      )
      norm = colors.BoundaryNorm(np.arange(-0.5, 9.5, 1), cmap.N)
      numeric = np.zeros_like(self.grid, dtype=int)
      mapping = {
          CellType.EMPTY: 0,
          CellType.WALL: 1,
          CellType.SLIPPERY: 2,
          CellType.GOAL: 3,
          CellType.START: 4,
          CellType.TRAP: 5,
          CellType.KEY: 6,
          CellType.TELEPORT_A: 7,
          CellType.TELEPORT_B: 8,
      }
      for r in range(self.n_rows):
          for c in range(self.n_cols):
              numeric[r, c] = mapping.get(CellType(self.grid[r, c]), 0)
      enemy = self._enemy_pos()
      if enemy is not None:
          numeric[enemy] = 5
      numeric[self.agent_pos] = 4

      fig, ax = plt.subplots(figsize=(5, 5))
      ax.imshow(numeric, cmap=cmap, norm=norm)
      ax.set_xticks(range(self.n_cols))
      ax.set_yticks(range(self.n_rows))
      ax.grid(True, color="white", linewidth=0.5)
      ax.set_title("Grid Room")
      fig.tight_layout()
      return fig
