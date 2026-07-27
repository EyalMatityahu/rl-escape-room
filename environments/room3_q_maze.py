from __future__ import annotations

import random
from collections import deque

from environments.grid_env import GridConfig, GridEnv


# Adjacent back-and-forth patrol (1 cell per agent step when enemy_period=1).
ENEMY_PATH = [(4, 4), (4, 5), (4, 6), (4, 5)]
DEFAULT_LAYOUT = [
    "A...1.....",
    ".####.#...",
    ".S..#..S..",
    ".#.##.#...",
    "..T.......",
    ".####.#...",
    "..S..2.S..",
    "......G...",
    "..........",
    "..........",
]
VALID_CHARS = set(".#SGAT12")


def _neighbors(r: int, c: int, n: int = 10) -> list[tuple[int, int]]:
    return [
        (nr, nc)
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1))
        if 0 <= (nr := r + dr) < n and 0 <= (nc := c + dc) < n
    ]


def _reachable(grid: list[list[str]], start: tuple[int, int], goal: tuple[int, int]) -> bool:
    queue = deque([start])
    seen = {start}
    while queue:
        pos = queue.popleft()
        if pos == goal:
            return True
        for nxt in _neighbors(*pos):
            if nxt in seen or grid[nxt[0]][nxt[1]] in ("#", "T"):
                continue
            seen.add(nxt)
            queue.append(nxt)
    return False


def _open_cells(layout: list[str]) -> list[tuple[int, int]]:
    return [
        (r, c)
        for r, row in enumerate(layout)
        for c, ch in enumerate(row)
        if ch not in ("#",)
    ]


def build_enemy_patrol(layout: list[str], seed: int | None = None) -> list[tuple[int, int]]:
    """Short adjacent back-and-forth route on open cells (Benny-style patrol)."""
    rng = random.Random(seed)
    opens = set(_open_cells(layout))
    # Prefer the default corridor when it exists on this map
    if all(p in opens for p in ENEMY_PATH):
        return list(ENEMY_PATH)

    candidates = [p for p in opens if layout[p[0]][p[1]] in (".", "S", "1", "2")]
    if not candidates:
        candidates = list(opens)
    rng.shuffle(candidates)

    for start in candidates:
        path = [start]
        pos = start
        for _ in range(2):
            opts = [n for n in _neighbors(*pos) if n in opens and n not in path]
            if not opts:
                break
            pos = rng.choice(opts)
            path.append(pos)
        if len(path) >= 3:
            # Walk out then back: A-B-C-B (length 4, adjacent steps)
            return [path[0], path[1], path[2], path[1]]

    # Fallback: stay on one open cell (still Markov with 1 phase)
    cell = candidates[0] if candidates else (0, 0)
    return [cell]


def validate_room3_layout(layout: list[str]) -> tuple[bool, str]:
    if len(layout) != 10 or any(len(row) != 10 for row in layout):
        return False, "Map must be exactly 10×10."
    flat = "".join(layout)
    if any(ch not in VALID_CHARS for ch in flat):
        return False, "Invalid cell character."
    for symbol, label in (("A", "Start"), ("G", "Goal"), ("1", "Teleport 1"), ("2", "Teleport 2")):
        if flat.count(symbol) != 1:
            return False, f"Place exactly one {label}."
    if "S" not in flat or "T" not in flat:
        return False, "Map needs slippery cells and at least one trap."

    grid = [list(row) for row in layout]
    start = next((r, c) for r in range(10) for c in range(10) if grid[r][c] == "A")
    goal = next((r, c) for r in range(10) for c in range(10) if grid[r][c] == "G")
    if not _reachable(grid, start, goal):
        return False, "Start cannot reach the Goal."
    return True, ""


def generate_random_room3_layout(seed: int | None = None) -> list[str]:
    """Random Room 3 map with route, teleports, traps, and space for a patrol."""
    rng = random.Random(seed)
    all_cells = [(r, c) for r in range(10) for c in range(10)]

    for attempt in range(200):
        grid = [["." for _ in range(10)] for _ in range(10)]
        for r, c in rng.sample(all_cells, rng.randint(8, 18)):
            grid[r][c] = "#"

        floors = [(r, c) for r, c in all_cells if grid[r][c] == "."]
        if len(floors) < 18:
            continue
        start, goal = rng.sample(floors, 2)
        if abs(start[0] - goal[0]) + abs(start[1] - goal[1]) < 6:
            continue
        if not _reachable(grid, start, goal):
            continue

        remaining = [p for p in floors if p not in (start, goal)]
        traps = rng.sample(remaining, rng.randint(1, min(3, len(remaining))))
        for r, c in traps:
            grid[r][c] = "T"
        if not _reachable(grid, start, goal):
            continue

        remaining = [p for p in remaining if p not in traps]
        teleport_a, teleport_b = rng.sample(remaining, 2)
        remaining = [p for p in remaining if p not in (teleport_a, teleport_b)]
        slips = rng.sample(remaining, rng.randint(4, min(9, len(remaining))))

        grid[start[0]][start[1]] = "A"
        grid[goal[0]][goal[1]] = "G"
        grid[teleport_a[0]][teleport_a[1]] = "1"
        grid[teleport_b[0]][teleport_b[1]] = "2"
        for r, c in slips:
            grid[r][c] = "S"

        layout = ["".join(row) for row in grid]
        ok, _ = validate_room3_layout(layout)
        if not ok:
            continue
        patrol = build_enemy_patrol(layout, seed=(None if seed is None else seed + attempt))
        if len(patrol) >= 3 and all(
            abs(a[0] - b[0]) + abs(a[1] - b[1]) == 1 for a, b in zip(patrol, patrol[1:])
        ):
            return layout
    return list(DEFAULT_LAYOUT)


def create_room3(
    layout: list[str] | None = None,
    enemy_path: list[tuple[int, int]] | None = None,
) -> GridEnv:
    """Harder maze: teleports, traps, and a fixed adjacent patrol enemy.

    State is (position, enemy_phase) — same Markov setup as Benny's tabular Q demo.
    enemy_period=1 → enemy advances one adjacent patrol cell after every agent move.
    """
    used_layout = layout or DEFAULT_LAYOUT
    path = enemy_path or build_enemy_patrol(used_layout)
    config = GridConfig(
        layout=used_layout,
        step_penalty=0.2,
        goal_bonus=20.0,
        trap_penalty=12.0,
        enemy_penalty=12.0,
        slippery_prob=0.6,
        max_steps=180,
        enemy_path=path,
        enemy_period=1,
        enemy_random_walk=False,
    )
    return GridEnv(config)
