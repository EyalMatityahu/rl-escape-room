from environments.grid_env import GridConfig, GridEnv


def create_room3() -> GridEnv:
    """Harder maze with teleports, traps, and a patrol enemy for Q-Learning."""
    layout = [
        "##########",
        "#A...1...#",
        "#.####.#.#",
        "#.S..#..S#",
        "#.#.##.#.#",
        "#..T#..2.#",
        "#.####.#.#",
        "#..S....S#",
        "#......G.#",
        "##########",
    ]
    enemy_path = [(4, 5), (4, 6), (4, 7), (4, 6)]
    config = GridConfig(
        layout=layout,
        step_penalty=0.2,
        goal_bonus=20.0,
        trap_penalty=12.0,
        slippery_prob=0.6,
        max_steps=180,
        enemy_path=enemy_path,
        enemy_period=3,
    )
    return GridEnv(config)
