from __future__ import annotations

import random
from collections import deque

from environments.grid_env import GridConfig, GridEnv

# 10×10, no outer wall ring — leaving the board keeps the agent in place.
DEFAULT_LAYOUT = [
    "A...S.....",
    ".####.#...",
    ".S..K.S...",
    ".#.##.#...",
    ".S....S...",
    ".######...",
    "...S......",
    "......G...",
    "..........",
    "..........",
]

VALID_CHARS = set(".#SGAKT12")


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
            if (nr, nc) in seen or grid[nr][nc] == "#":
                continue
            seen.add((nr, nc))
            q.append((nr, nc))
    return False


def validate_room1_layout(layout: list[str], require_key: bool = True) -> tuple[bool, str]:
    """Return (ok, error_message)."""
    if len(layout) != 10 or any(len(row) != 10 for row in layout):
        return False, "Map must be exactly 10×10."
    flat = "".join(layout)
    if any(ch not in VALID_CHARS for ch in flat):
        return False, "Invalid cell character."
    if flat.count("A") != 1:
        return False, "Place exactly one Start (A)."
    if flat.count("G") != 1:
        return False, "Place exactly one Goal (G)."
    if require_key and flat.count("K") != 1:
        return False, "Place exactly one Key (K)."
    if "S" not in flat:
        return False, "Add at least one slippery cell (S)."

    grid = [list(row) for row in layout]
    start = next((r, c) for r in range(10) for c in range(10) if grid[r][c] == "A")
    goal = next((r, c) for r in range(10) for c in range(10) if grid[r][c] == "G")
    if require_key:
        key = next((r, c) for r in range(10) for c in range(10) if grid[r][c] == "K")
        if not _reachable(grid, start, key):
            return False, "Start cannot reach the Key (blocked by walls)."
        if not _reachable(grid, key, goal):
            return False, "Key cannot reach the Goal (blocked by walls)."
    elif not _reachable(grid, start, goal):
        return False, "Start cannot reach the Goal (blocked by walls)."
    return True, ""


def generate_random_room1_layout(seed: int | None = None) -> list[str]:
    """Random 10×10 layout with no outer border; edges stay-in-place if you walk off."""
    rng = random.Random(seed)
    n = 10

    for _ in range(120):
        grid = [["." for _ in range(n)] for _ in range(n)]
        cells = [(r, c) for r in range(n) for c in range(n)]
        wall_count = rng.randint(8, 18)
        for r, c in rng.sample(cells, wall_count):
            grid[r][c] = "#"

        floors = [(r, c) for r in range(n) for c in range(n) if grid[r][c] == "."]
        if len(floors) < 14:
            continue

        start, key, goal = rng.sample(floors, 3)
        if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) < 6:
            continue
        if not _reachable(grid, start, key) or not _reachable(grid, key, goal):
            continue

        grid[start[0]][start[1]] = "A"
        grid[key[0]][key[1]] = "K"
        grid[goal[0]][goal[1]] = "G"

        remaining = [p for p in floors if p not in (start, key, goal)]
        slip_count = min(len(remaining), rng.randint(4, 9))
        for r, c in rng.sample(remaining, slip_count):
            grid[r][c] = "S"

        layout = ["".join(row) for row in grid]
        ok, _ = validate_room1_layout(layout)
        if ok:
            return layout

    return list(DEFAULT_LAYOUT)


def create_room1(layout: list[str] | None = None) -> GridEnv:
    """Ice room with slippery tiles and a required key before the exit."""
    config = GridConfig(
        layout=layout or DEFAULT_LAYOUT,
        step_penalty=0.0,
        goal_bonus=100.0,
        require_key=True,
        slippery_prob=0.8,
        max_steps=150,
    )
    return GridEnv(config)
