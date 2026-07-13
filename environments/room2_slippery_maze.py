from environments.grid_env import GridConfig, GridEnv


def create_room2() -> GridEnv:
    """Slippery maze with trap cells for SARSA."""
    layout = [
        "##########",
        "#A..S..T.#",
        "#.####.#.#",
        "#.S..#..S#",
        "#.#.##.#.#",
        "#..S#..S.#",
        "#.####.#.#",
        "#..S....S#",
        "#......G.#",
        "##########",
    ]
    config = GridConfig(
        layout=layout,
        step_penalty=0.15,
        goal_bonus=15.0,
        trap_penalty=10.0,
        slippery_prob=0.65,
        max_steps=200,
    )
    return GridEnv(config)
