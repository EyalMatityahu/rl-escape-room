"""Shared Streamlit visual theme."""

from __future__ import annotations

import streamlit as st

# Frost-lab palette: deep ink, ice cyan, signal amber — not purple / cream AI defaults.
GLOBAL_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Syne:wght@600;700;800&family=Outfit:wght@300;400;500;600&display=swap');

html, body, [class*="css"] {
  font-family: "Outfit", sans-serif;
}

.stApp {
  background:
    radial-gradient(1200px 700px at 12% -10%, rgba(56, 189, 198, 0.18), transparent 55%),
    radial-gradient(900px 600px at 88% 8%, rgba(232, 168, 56, 0.12), transparent 50%),
    linear-gradient(165deg, #0b1218 0%, #12202b 42%, #0e1a22 100%);
  color: #e8eef2;
}

.stApp::before {
  content: "";
  position: fixed;
  inset: 0;
  pointer-events: none;
  z-index: 0;
  background-image:
    linear-gradient(rgba(125, 185, 198, 0.05) 1px, transparent 1px),
    linear-gradient(90deg, rgba(125, 185, 198, 0.05) 1px, transparent 1px);
  background-size: 48px 48px;
  mask-image: radial-gradient(ellipse at center, black 35%, transparent 80%);
  animation: gridDrift 28s linear infinite;
}

@keyframes gridDrift {
  from { background-position: 0 0, 0 0; }
  to { background-position: 48px 48px, 48px 48px; }
}

@keyframes riseIn {
  from { opacity: 0; transform: translateY(18px); }
  to { opacity: 1; transform: translateY(0); }
}

@keyframes pulseGlow {
  0%, 100% { box-shadow: 0 0 0 0 rgba(56, 189, 198, 0.0); }
  50% { box-shadow: 0 0 28px 2px rgba(56, 189, 198, 0.22); }
}

#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"],
[data-testid="stDecoration"],
[data-testid="stStatusWidget"],
.stDeployButton { display: none !important; }

section.main > div {
  padding-top: 1.25rem;
  position: relative;
  z-index: 1;
}

h1, h2, h3, .stMarkdown h1, .stMarkdown h2 {
  font-family: "Syne", sans-serif !important;
  letter-spacing: -0.02em;
  color: #f4f8fb !important;
}

p, label, .stMarkdown, .stCaption, .stText {
  color: #c5d4dc !important;
}

[data-testid="stSidebar"] {
  background: linear-gradient(180deg, #0d1620 0%, #101c27 100%);
  border-right: 1px solid rgba(125, 185, 198, 0.15);
  display: flex !important;
  visibility: visible !important;
}

[data-testid="stSidebar"] * {
  color: #d7e4ea !important;
}

/* Keep Navigation usable; do not let Streamlit collapse hide the left rail. */
section[data-testid="stSidebar"] > div:first-child {
  width: 16rem !important;
}

div.stButton > button {
  font-family: "Outfit", sans-serif;
  font-weight: 500;
  border-radius: 10px;
  border: 1px solid rgba(125, 185, 198, 0.28);
  background: linear-gradient(180deg, rgba(28, 46, 58, 0.95), rgba(16, 28, 38, 0.98));
  color: #eef5f8;
  transition: transform 0.18s ease, border-color 0.18s ease, box-shadow 0.18s ease;
}

div.stButton > button:hover {
  transform: translateY(-2px);
  border-color: rgba(56, 189, 198, 0.55);
  box-shadow: 0 10px 24px rgba(0, 0, 0, 0.35);
  color: #fff;
}

div.stButton > button[kind="primary"] {
  background: linear-gradient(135deg, #1f6f78 0%, #2a9aa5 55%, #e8a838 160%);
  border: none;
  color: #081018;
  font-weight: 600;
  animation: pulseGlow 3.6s ease-in-out infinite;
}

div.stButton > button[kind="primary"]:hover {
  filter: brightness(1.06);
}

.home-hero {
  animation: riseIn 0.7s ease-out both;
  padding: 2.5rem 0 1.5rem;
  text-align: left;
  max-width: 920px;
}

.home-brand {
  font-family: "Syne", sans-serif;
  font-size: clamp(2.6rem, 6vw, 4.4rem);
  font-weight: 800;
  line-height: 0.95;
  margin: 0;
  background: linear-gradient(105deg, #f7fbff 10%, #7ec8d4 55%, #e8a838 120%);
  -webkit-background-clip: text;
  background-clip: text;
  color: transparent;
}

.home-tagline {
  font-family: "Outfit", sans-serif;
  font-weight: 300;
  font-size: 1.15rem;
  color: #a8bfc9;
  margin: 1rem 0 0;
  max-width: 34rem;
  letter-spacing: 0.01em;
}

.home-team {
  font-family: "Outfit", sans-serif;
  font-weight: 400;
  font-size: 0.9rem;
  letter-spacing: 0.08em;
  text-transform: uppercase;
  color: #7ec8d4;
  margin: 0.55rem 0 0;
}

.home-rule {
  width: 72px;
  height: 3px;
  margin: 1.4rem 0 2rem;
  border: none;
  background: linear-gradient(90deg, #38bdc6, #e8a838);
  animation: riseIn 0.9s ease-out 0.1s both;
}

.room-panel {
  animation: riseIn 0.75s ease-out 0.15s both;
  margin-top: 0.5rem;
}

.room-kicker {
  font-family: "Outfit", sans-serif;
  font-size: 0.78rem;
  font-weight: 500;
  letter-spacing: 0.16em;
  text-transform: uppercase;
  color: #7ec8d4;
  margin: 0 0 0.85rem;
}

.room-meta {
  font-size: 0.82rem;
  color: #8fa6b1;
  margin: 0.35rem 0 1.1rem;
  min-height: 1.2rem;
}

.room-page-head {
  animation: riseIn 0.45s ease-out both;
  margin-bottom: 0.75rem;
}
</style>
"""


def inject_theme() -> None:
    st.markdown(GLOBAL_CSS, unsafe_allow_html=True)


def render_home_hero() -> None:
    st.markdown(
        """
        <div class="home-hero">
          <p class="home-brand">RL Escape Room</p>
          <p class="home-tagline">Five rooms. Five algorithms.</p>
          <p class="home-team">Amit Cohen · Adi Vaknin · Eyal Matityahu</p>
          <hr class="home-rule" />
        </div>
        <div class="room-panel">
          <p class="room-kicker">Enter a room</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


ROOM_CARDS = [
    ("room1", "01", "Dynamic Programming", "home_r1"),
    ("room2", "02", "SARSA", "home_r2"),
    ("room3", "03", "Q-Learning", "home_r3"),
    ("room4", "04", "Continuous FA", "home_r4"),
    ("room5", "05", "Obstacles & Vision", "home_r5"),
]


def render_home_rooms(go_to) -> None:
    # Assignment: 4 required rooms + optional Room 5
    rows = [ROOM_CARDS[:3], ROOM_CARDS[3:]]
    for row in rows:
        cols = st.columns(3, gap="medium")
        for col, card in zip(cols, row):
            page_id, num, title, key = card
            with col:
                st.markdown(
                    f'<p class="room-kicker" style="margin-bottom:0.4rem">{num}</p>',
                    unsafe_allow_html=True,
                )
                if st.button(title, use_container_width=True, key=key):
                    go_to(page_id)
