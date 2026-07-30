from __future__ import annotations

import random
from collections import deque

from environments.grid_env import GridConfig, GridEnv

# 10×10, no outer wall ring — leaving the board keeps the agent in place.
DEFAULT_LAYOUT = [
    "A..S..T...",
    ".####.#...",
    ".S..#..S..",
    ".#.##.#...",
    "..S#..S...",
    ".####.#...",
    "..S....S..",
    "......G...",
    "..........",
    "..........",
]

VALID_CHARS = set(".#SGAT")


def _neighbors(r: int, c: int, n: int = 10) -> list[tuple[int, int]]:
    out = []
    for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
        nr, nc = r + dr, c + dc
        if 0 <= nr < n and 0 <= nc < n:
            out.append((nr, nc))
    return out


def _reachable(grid: list[list[str]], start: tuple[int, int], goal: tuple[int, int]) -> bool:
    n = len(grid)
    q = deque([start])
    seen = {start}
    while q:
        r, c = q.popleft()
        if (r, c) == goal:
            return True
        for nr, nc in _neighbors(r, c, n):
            if (nr, nc) in seen:
                continue
            ch = grid[nr][nc]
            if ch in ("#", "T"):
                continue
            seen.add((nr, nc))
            q.append((nr, nc))
    return False


def validate_room2_layout(layout: list[str]) -> tuple[bool, str]:
    if len(layout) != 10 or any(len(row) != 10 for row in layout):
        return False, "Map must be exactly 10×10."
    flat = "".join(layout)
    if any(ch not in VALID_CHARS for ch in flat):
        return False, "Invalid cell character."
    if flat.count("A") != 1:
        return False, "Place exactly one Start (A)."
    if flat.count("G") != 1:
        return False, "Place exactly one Goal (G)."
    if "S" not in flat:
        return False, "Add at least one slippery cell (S)."
    if "T" not in flat:
        return False, "Add at least one trap (T)."

    grid = [list(row) for row in layout]
    start = next((r, c) for r in range(10) for c in range(10) if grid[r][c] == "A")
    goal = next((r, c) for r in range(10) for c in range(10) if grid[r][c] == "G")
    if not _reachable(grid, start, goal):
        return False, "Start cannot reach the Goal (blocked by walls/traps)."
    return True, ""


def generate_random_room2_layout(seed: int | None = None) -> list[str]:
    """Random 10×10 SARSA map: walls, slippery, traps; start reachable to goal."""
    rng = random.Random(seed)
    n = 10

    for _ in range(150):
        grid = [["." for _ in range(n)] for _ in range(n)]
        cells = [(r, c) for r in range(n) for c in range(n)]
        wall_count = rng.randint(8, 18)
        for r, c in rng.sample(cells, wall_count):
            grid[r][c] = "#"

        floors = [(r, c) for r in range(n) for c in range(n) if grid[r][c] == "."]
        if len(floors) < 16:
            continue

        start, goal = rng.sample(floors, 2)
        if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) < 6:
            continue
        if not _reachable(grid, start, goal):
            continue

        remaining = [p for p in floors if p not in (start, goal)]
        trap_count = min(len(remaining), rng.randint(1, 3))
        traps = rng.sample(remaining, trap_count)
        for r, c in traps:
            grid[r][c] = "T"

        # Re-check reachability after traps (traps block the path)
        if not _reachable(grid, start, goal):
            continue

        remaining = [p for p in remaining if p not in traps]
        slip_count = min(len(remaining), rng.randint(4, 9))
        for r, c in rng.sample(remaining, slip_count):
            grid[r][c] = "S"

        grid[start[0]][start[1]] = "A"
        grid[goal[0]][goal[1]] = "G"

        layout = ["".join(row) for row in grid]
        ok, _ = validate_room2_layout(layout)
        if ok:
            return layout

    return list(DEFAULT_LAYOUT)


def create_room2(layout: list[str] | None = None) -> GridEnv:
    """Slippery maze with trap cells for SARSA (no outer wall ring)."""
    config = GridConfig(
        layout=layout or DEFAULT_LAYOUT,
        step_penalty=0.0,
        goal_bonus=15.0,
        trap_penalty=10.0,
        slippery_prob=0.70,
        max_steps=200,
        exclusive_terminal_reward=True,
    )
    return GridEnv(config)
