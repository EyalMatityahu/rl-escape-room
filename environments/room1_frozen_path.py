from environments.grid_env import GridConfig, GridEnv


def create_room1() -> GridEnv:
    """Ice corridor with slippery tiles and a required key before the exit."""
    layout = [
        "##########",
        "#A...S...#",
        "#.####.#.#",
        "#.S..K.S.#",
        "#.#.##.#.#",
        "#.S....S.#",
        "#.######.#",
        "#...S....#",
        "#......G.#",
        "##########",
    ]
    config = GridConfig(
        layout=layout,
        step_penalty=0.1,
        goal_bonus=12.0,
        require_key=True,
        slippery_prob=0.7,
        max_steps=150,
    )
    return GridEnv(config)
