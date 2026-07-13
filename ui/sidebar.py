from __future__ import annotations

import streamlit as st

from algorithms.function_approx import FAConfig
from algorithms.tabular_rl import TabularConfig


def _key(prefix: str, name: str) -> str:
    return f"{prefix}_{name}"


def room1_sidebar(key_prefix: str = "room1") -> dict:
    st.sidebar.subheader("Room 1 - Dynamic Programming")
    return {
        "method": st.sidebar.selectbox(
            "DP Method",
            ["policy_iteration", "value_iteration"],
            key=_key(key_prefix, "method"),
        ),
        "gamma": st.sidebar.slider(
            "Gamma", 0.80, 0.999, 0.99, 0.001, key=_key(key_prefix, "gamma")
        ),
    }


def tabular_sidebar(default_alpha: float = 0.1, key_prefix: str = "tabular") -> tuple[TabularConfig, int]:
    st.sidebar.subheader("Tabular RL Settings")
    episodes = st.sidebar.slider(
        "Episodes", 100, 3000, 800, 100, key=_key(key_prefix, "episodes")
    )
    alpha = st.sidebar.slider(
        "Alpha", 0.01, 0.5, default_alpha, 0.01, key=_key(key_prefix, "alpha")
    )
    gamma = st.sidebar.slider(
        "Gamma", 0.80, 0.999, 0.99, 0.001, key=_key(key_prefix, "gamma")
    )
    epsilon_start = st.sidebar.slider(
        "Epsilon Start", 0.1, 1.0, 1.0, 0.05, key=_key(key_prefix, "epsilon_start")
    )
    epsilon_end = st.sidebar.slider(
        "Epsilon End", 0.01, 0.2, 0.05, 0.01, key=_key(key_prefix, "epsilon_end")
    )
    epsilon_decay = st.sidebar.slider(
        "Epsilon Decay", 0.990, 0.999, 0.995, 0.001, key=_key(key_prefix, "epsilon_decay")
    )
    config = TabularConfig(
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
    )
    return config, episodes


def fa_sidebar(key_prefix: str = "fa") -> tuple[FAConfig, int]:
    st.sidebar.subheader("Function Approximation")
    episodes = st.sidebar.slider(
        "Episodes", 100, 2000, 500, 50, key=_key(key_prefix, "episodes")
    )
    alpha = st.sidebar.slider(
        "Alpha", 0.01, 0.2, 0.05, 0.01, key=_key(key_prefix, "alpha")
    )
    gamma = st.sidebar.slider(
        "Gamma", 0.80, 0.999, 0.95, 0.01, key=_key(key_prefix, "gamma")
    )
    epsilon_start = st.sidebar.slider(
        "Epsilon Start", 0.1, 1.0, 1.0, 0.05, key=_key(key_prefix, "epsilon_start")
    )
    epsilon_end = st.sidebar.slider(
        "Epsilon End", 0.01, 0.2, 0.05, 0.01, key=_key(key_prefix, "epsilon_end")
    )
    epsilon_decay = st.sidebar.slider(
        "Epsilon Decay", 0.990, 0.999, 0.995, 0.001, key=_key(key_prefix, "epsilon_decay")
    )
    num_tilings = st.sidebar.slider(
        "Tile Codings", 4, 16, 8, 1, key=_key(key_prefix, "num_tilings")
    )
    tile_width = st.sidebar.slider(
        "Tile Width", 0.5, 2.0, 1.0, 0.1, key=_key(key_prefix, "tile_width")
    )
    config = FAConfig(
        alpha=alpha,
        gamma=gamma,
        epsilon_start=epsilon_start,
        epsilon_end=epsilon_end,
        epsilon_decay=epsilon_decay,
        num_tilings=num_tilings,
        tile_width=tile_width,
    )
    return config, episodes


def room5_sidebar(key_prefix: str = "room5") -> tuple[FAConfig, int, float]:
    config, episodes = fa_sidebar(key_prefix=key_prefix)
    vision_range = st.sidebar.slider(
        "Vision Range (m)", 1.0, 5.0, 3.0, 0.5, key=_key(key_prefix, "vision_range")
    )
    return config, episodes, vision_range
