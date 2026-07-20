"""TEMP STUDY NOTES — remove this file (or turn off the toggle) before final submission."""

from __future__ import annotations

import streamlit as st


def temp_banner() -> bool:
    """Global toggle for temporary study comments. Returns True if notes should show."""
    st.sidebar.subheader("TEMP Study Mode")
    show = st.sidebar.toggle(
        "Show study comments (remove later)",
        value=True,
        key="temp_study_mode",
        help="Turn OFF before final demo/submission if you want a clean UI.",
    )
    if show:
        st.sidebar.caption("These yellow notes are temporary learning aids.")
    st.sidebar.markdown("---")
    return show


def note(title: str, body: str) -> None:
    """Temporary yellow study box. Easy to find later with TEMP STUDY."""
    st.markdown(
        f"""
<div style="
    background:#fff8d6;
    border-left:6px solid #e6b800;
    padding:0.85rem 1rem;
    margin:0.6rem 0 1rem 0;
    border-radius:4px;
">
  <div style="font-weight:700; margin-bottom:0.35rem;">TEMP STUDY — {title}</div>
  <div style="line-height:1.45;">{body}</div>
</div>
""",
        unsafe_allow_html=True,
    )


def step(number: int, title: str, body: str) -> None:
    st.markdown(f"**Step {number}: {title}**")
    st.caption(body)


HOME_NOTES = """
This project is an <b>escape room</b> with 5 rooms.<br><br>
• Each room uses a <b>different RL algorithm</b>.<br>
• Faster escape = higher reward (step penalty).<br>
• Use the sidebar to change hyperparameters.<br>
• Train / Solve → look at graphs → replay the episode.<br><br>
Go room by room from the <b>Home</b> page buttons.
Only the selected room's hyperparameters appear in the sidebar.
Use <b>Back to Home</b> in the sidebar to return.
"""

ROOM1_INTRO = """
<b>Why Dynamic Programming?</b> The environment model is <b>known</b>
(we know transition probabilities), so we can compute the optimal policy
without trial-and-error learning.<br><br>
<b>What you should look at first:</b> the colored map below.<br>
• Yellow = Start (A)<br>
• Green = Goal / Exit (G)<br>
• Light blue = Slippery ice (S)<br>
• Purple = Key (K) — must pick it up before exit works<br>
• Black = Wall<br><br>
<b>Slippery odds (KNOWN — used by DP):</b><br>
• 70% go the intended direction<br>
• 15% slip left · 15% slip right<br>
These probabilities are hardcoded in <code>slippery_prob=0.7</code>
and built into the transition model <code>P(s'|s,a)</code>.<br><br>
<b>Policy Iteration</b> = evaluate a policy, then improve it, repeat.<br>
<b>Value Iteration</b> = repeatedly update state values with max over actions,
then read off a policy.<br><br>
When you click <b>Solve</b>: build transition model → run DP → show values/arrows → replay path.
"""

ROOM1_AFTER = """
<b>DP Convergence graph:</b> mean state value while the algorithm iterates.
When it flattens, the solution stabilized.<br><br>
<b>Heatmap + arrows:</b> color = how good a cell is (V). Arrow = best action (policy).<br><br>
<b>Stage replay:</b> pick a DP iteration (early → final) to see what the policy
looked like at that stage — same idea as episode replay in Rooms 2–5.
"""

ROOM2_INTRO = """
<b>Why SARSA?</b> Model is <b>unknown</b>. Agent learns by interacting.<br>
SARSA is <b>on-policy</b>: update uses the next action the agent actually takes.<br><br>
Update idea:<br>
<code>Q(s,a) ← Q(s,a) + α [ r + γ Q(s',a') − Q(s,a) ]</code><br><br>
Map legend:<br>
• Yellow Start • Green Goal • Blue Slippery • Red Trap (bad!)<br><br>
Sidebar knobs:<br>
• <b>alpha</b> = learning rate<br>
• <b>gamma</b> = how much future reward matters<br>
• <b>epsilon</b> = exploration (random actions)<br>
• <b>episodes</b> = how many training games<br><br>
Click <b>Train SARSA</b>, wait, then inspect learning curves + replay.
"""

ROOM2_AFTER = """
<b>Episode Reward:</b> should trend up if learning works.<br>
<b>Steps:</b> often goes down (escapes faster).<br>
<b>Success rate:</b> rising = agent escapes more often.<br>
<b>Epsilon:</b> falls over time = less random exploration.<br><br>
Replay early vs late episodes to see improvement.
"""

ROOM3_INTRO = """
<b>Why Q-Learning?</b> Still unknown model, but <b>off-policy</b>.
Update uses <b>max</b> over next actions (optimal action), not the action taken.<br><br>
<code>Q(s,a) ← Q(s,a) + α [ r + γ max<sub>a'</sub> Q(s',a') − Q(s,a) ]</code><br><br>
Harder room than Room 2:<br>
• Teleports (1 ↔ 2)<br>
• Trap<br>
• Patrol enemy (moving danger)<br>
• Higher step cost<br><br>
Compare later with Room 2 in the Compare tab.
"""

ROOM3_AFTER = """
Look for success rate rising despite traps/enemy/teleports.<br>
Q-Learning can learn a more “optimal” policy while still exploring
(because it bootstraps from max Q, not the exploratory action).
"""

ROOM4_INTRO = """
No more grid cells. State is continuous:<br>
<code>(x, y, vx, vy)</code> inside a 10×10 meter room.<br>
Each action sets velocity; time step dt = 0.02s.<br><br>
Tabular Q-table cannot cover infinite positions → we use
<b>linear function approximation + tile coding</b>.<br><br>
Map: green square = goal zone. Red dot = agent start (bottom-left area).<br>
Train, then replay the continuous trajectory.
"""

ROOM4_AFTER = """
Same learning-curve idea as Rooms 2–3, but state is continuous.<br>
If success stays near 0: try more episodes, different alpha/gamma, or more tilings.
"""

ROOM5_INTRO = """
Same physics as Room 4, plus <b>dynamic obstacles</b> (0.5m wide).<br>
Agent only “sees” obstacles within <b>vision range</b> (sidebar).<br>
Observation = dynamics + relative nearest visible obstacle.<br><br>
After training, use <b>Evaluate on Random Rooms</b> to test a new layout.
"""

ROOM5_AFTER = """
Collision ends the episode with a penalty.<br>
Random-room eval checks whether the policy generalizes beyond training layouts.
"""

COMPARE_NOTES = """
SARSA = on-policy (safer / follows exploration policy).<br>
Q-Learning = off-policy (learns optimal while exploring).<br>
Compare final success rate and how smooth the reward curves look.
"""
