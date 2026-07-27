"""Inline HTML grid maps via components.html (reliable rendering in Streamlit)."""

from __future__ import annotations

import html as html_lib

import streamlit as st
import streamlit.components.v1 as components

from environments.grid_env import CellType, GridEnv

CELL_STYLE = {
    ".": ("#e8eef2", "#334455", ""),
    "#": ("#1a1f2e", "#ffffff", ""),
    "S": ("#b8e4f0", "#0b3a4a", "~"),
    "G": ("#c8f0c8", "#1a5c2e", "G"),
    "A": ("#ffe566", "#5a4a00", "A"),
    "T": ("#f5c4c4", "#6a1010", "X"),
    "K": ("#e0c8f5", "#4a2a6a", "K"),
    "1": ("#f0d0b0", "#5a3010", "1"),
    "2": ("#b8f0e8", "#0a4038", "2"),
}

TYPE_TO_CHAR = {
    CellType.EMPTY: ".",
    CellType.WALL: "#",
    CellType.SLIPPERY: "S",
    CellType.GOAL: "G",
    CellType.START: "A",
    CellType.TRAP: "T",
    CellType.KEY: "K",
    CellType.TELEPORT_A: "1",
    CellType.TELEPORT_B: "2",
}

PINK_AGENT = "#ff4d8d"
PATH_LINE = "#ff4d8d"

BOARD_WIDTH = 420
LEGEND_ROW_HEIGHT = 22


def _legend_rows(labels: list[str], width: int = BOARD_WIDTH) -> int:
    """How many lines the flex-wrapped legend needs, so the iframe is tall enough."""
    rows, used = 1, 0.0
    for text in labels:
        item = 17 + 6.6 * len(text)  # swatch + gap + approx text width
        if used and used + 12 + item > width:
            rows += 1
            used = item
        else:
            used += (12 if used else 0) + item
    return rows


def _path_svg(trajectory: list[tuple[int, int]], n: int) -> str:
    if len(trajectory) < 2:
        return ""
    pts = " ".join(f"{c + 0.5},{r + 0.5}" for r, c in trajectory)
    r0, c0 = trajectory[0]
    r1, c1 = trajectory[-1]
    return f"""
    <svg class="path-svg" viewBox="0 0 {n} {n}" preserveAspectRatio="none">
      <polyline points="{pts}" fill="none" stroke="{PATH_LINE}"
                stroke-width="0.22" stroke-linecap="round" stroke-linejoin="round"/>
      <circle cx="{c0 + 0.5}" cy="{r0 + 0.5}" r="0.22" fill="#f4c430" stroke="#333" stroke-width="0.06"/>
      <circle cx="{c1 + 0.5}" cy="{r1 + 0.5}" r="0.22" fill="#3cb371" stroke="#333" stroke-width="0.06"/>
    </svg>
    """


def render_html_grid(
    env: GridEnv,
    title: str = "Room map",
    trajectory: list[tuple[int, int]] | None = None,
    show_agent: bool = True,
    show_legend: bool = True,
    show_slip_info: bool = False,
    draw_path_line: bool = False,
    enemy_pos: tuple[int, int] | None = None,
) -> None:
    """Render the grid as a real HTML board (not escaped markdown text)."""
    n = env.n_rows
    path_set = set(trajectory or [])
    if trajectory:
        agent_pos = trajectory[-1]
    elif show_agent:
        agent_pos = env.agent_pos if env.agent_pos is not None else env.start_pos
    else:
        agent_pos = None

    enemy = enemy_pos if enemy_pos is not None else env._enemy_pos()

    cells = []
    for r in range(n):
        for c in range(n):
            ch = TYPE_TO_CHAR.get(CellType(env.grid[r, c]), ".")
            bg, fg, label = CELL_STYLE.get(ch, ("#e8eef2", "#334", ch))
            cls = "cell"
            if (r, c) in path_set:
                cls += " on-path"

            if enemy == (r, c):
                bg, fg, label = "#5a1010", "#fff", "E"

            agent = ""
            if show_agent and agent_pos == (r, c):
                agent = '<span class="agent"></span>'

            safe_label = html_lib.escape(label)
            cells.append(
                f'<div class="{cls}" style="background:{bg};color:{fg};">{safe_label}{agent}</div>'
            )

    path_svg = ""
    if draw_path_line and trajectory and len(trajectory) >= 2:
        path_svg = _path_svg(trajectory, n)

    legend = ""
    legend_rows = 0
    if show_legend:
        present = {
            TYPE_TO_CHAR.get(CellType(env.grid[r, c]), ".")
            for r in range(n)
            for c in range(n)
        }
        entries = [("#ffe566", "A Start"), ("#c8f0c8", "G Goal")]
        if "S" in present:
            entries.append(("#b8e4f0", "~ Slippery"))
        if "K" in present:
            entries.append(("#e0c8f5", "K Key"))
        if "T" in present:
            entries.append(("#f5c4c4", "X Trap"))
        if "1" in present or "2" in present:
            entries.append(("#f0d0b0", "1/2 Teleport"))
        if env.has_enemy:
            entries.append(("#5a1010", "E Enemy"))
        entries.append(("#1a1f2e", "Wall"))

        items = [
            f'<span><i class="sw" style="background:{color}"></i>{html_lib.escape(text)}</span>'
            for color, text in entries
        ]
        items.append('<span><i class="sw agent-sw"></i>Agent / path</span>')
        legend_rows = _legend_rows([text for _, text in entries] + ["Agent / path"])
        legend = f'<div class="legend">{"".join(items)}</div>'

    safe_title = html_lib.escape(title)
    doc = f"""<!DOCTYPE html>
<html><head><meta charset="utf-8"/>
<style>
  html, body {{
    margin: 0; padding: 0;
    background: transparent;
    font-family: system-ui, Segoe UI, sans-serif;
  }}
  .wrap {{ max-width: {BOARD_WIDTH}px; }}
  .title {{
    font-size: 12px; color: #8fa6b1; letter-spacing: 0.06em;
    text-transform: uppercase; margin: 0 0 8px;
  }}
  .board {{
    position: relative;
    background: #dfe7ee;
    border: 1px solid #9bb4c4;
    border-radius: 10px;
    padding: 12px;
  }}
  .grid {{
    display: grid;
    grid-template-columns: repeat({n}, 1fr);
    gap: 4px;
    position: relative;
    z-index: 1;
  }}
  .cell {{
    aspect-ratio: 1;
    display: flex;
    align-items: center;
    justify-content: center;
    border-radius: 4px;
    border: 1px solid #b7c9d6;
    font-weight: 700;
    font-size: 13px;
    position: relative;
  }}
  .cell.on-path {{
    box-shadow: inset 0 0 0 2px rgba(255, 77, 141, 0.45);
  }}
  .path-svg {{
    position: absolute;
    inset: 12px;
    width: calc(100% - 24px);
    height: calc(100% - 24px);
    pointer-events: none;
    z-index: 2;
  }}
  .agent {{
    position: absolute;
    width: 42%;
    height: 42%;
    border-radius: 50%;
    background: {PINK_AGENT};
    border: 2px solid #fff;
    box-shadow: 0 1px 5px rgba(0,0,0,0.35);
    z-index: 3;
  }}
  .legend {{
    display: flex; flex-wrap: wrap; gap: 8px 12px;
    margin-top: 8px; font-size: 12px; color: #8fa6b1;
  }}
  .legend span {{ display: inline-flex; align-items: center; gap: 5px; }}
  .sw {{ width: 12px; height: 12px; border-radius: 3px; display: inline-block; }}
  .agent-sw {{ border-radius: 50%; background: {PINK_AGENT}; }}
</style></head>
<body>
  <div class="wrap">
    <div class="title">{safe_title}</div>
    <div class="board">
      {path_svg}
      <div class="grid">{''.join(cells)}</div>
    </div>
    {legend}
  </div>
</body></html>"""

    height = 442
    if show_legend:
        height += 10 + legend_rows * LEGEND_ROW_HEIGHT
    if draw_path_line:
        height += 10
    components.html(doc, height=height, scrolling=False)

    if show_slip_info:
        p = env.config.slippery_prob
        side = (1.0 - p) / 2.0
        st.caption(
            f"Slippery: intended **{p:.0%}**, side slips **{side:.0%}** each. "
            f"Floor: 100%. Wall / off-board: stay in place."
        )
