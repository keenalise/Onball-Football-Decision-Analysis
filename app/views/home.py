"""Home: what the project is, how far it has got, and what to do next."""

from __future__ import annotations

import streamlit as st

from beyond_the_result.gui import jobs
from beyond_the_result.gui import steps as st_steps
from beyond_the_result.gui.steps import StepState

st.title("Football decision control panel")
st.markdown(
    "Was a pass, shot or carry a **good choice**, whether or not it worked? "
    "This project scores each decision against what a typical player would do."
)

steps = st_steps.pipeline()
done = sum(s.is_done for s in steps)
running = jobs.active()
upcoming = st_steps.next_step(steps)

if running:
    st.info(f"**{running.title}** is running now.", icon="⏳")
    st.page_link("views/run.py", label="Watch it", icon="▶️")
elif upcoming:
    st.warning(f"**Next: {upcoming.title}.** {upcoming.summary}", icon="👉")
    st.page_link("views/run.py", label="Go to Run steps", icon="▶️")
else:
    st.success("**Everything is built.** Try exploring a match.", icon="✅")
    st.page_link("views/match.py", label="Explore a match", icon="⚽")

st.subheader("How the code works, step by step")
st.progress(done / len(steps), text=f"{done} of {len(steps)} steps done")

BADGES = {
    StepState.DONE: ("Done", "green", "✅"),
    StepState.READY: ("Ready to run", "blue", "👉"),
    StepState.BLOCKED: ("Waiting", "gray", "⏸️"),
}
for start in range(0, len(steps), 3):
    for column, (number, step) in zip(
        st.columns(3), list(enumerate(steps, 1))[start : start + 3], strict=False
    ):
        with column.container(border=True, height="stretch"):
            label, colour, icon = BADGES[st_steps.state_of(step, steps)]
            st.markdown(f"**{number}. {step.icon} {step.title}**")
            st.badge(label, color=colour, icon=icon)
            st.write(step.summary)
            if step.last_updated:
                st.caption(f"Last updated {step.last_updated:%d %b %Y, %H:%M}")

with st.expander("What do these words mean?", icon="📖"):
    st.markdown(
        """
- **Decision:** one moment when a player on the ball passed, carried or shot.
- **Option:** something the player could have done at that moment.
- **Decision score (DQ):** the value of the chosen option minus the value of what a typical
  player would do. Above zero is better than typical; below zero is worse.
- **Model:** a program that has learned a pattern from past matches.
- **Training:** showing a model past examples so it can learn.
- **Error (Brier score):** how far predictions were from what happened. Lower is better.
        """
    )
