"""The control panel. Pages live in ``app/views``; logic in ``beyond_the_result.gui``.

Run with:
    uv run streamlit run app/control_panel.py
"""

from __future__ import annotations

import streamlit as st

from beyond_the_result.gui import jobs

st.set_page_config(page_title="Football decisions", page_icon="⚽", layout="wide")

page = st.navigation(
    [
        st.Page("views/home.py", title="Home", icon="🏠", default=True),
        st.Page("views/run.py", title="Run steps", icon="▶️"),
        st.Page("views/match.py", title="Explore a match", icon="⚽"),
        st.Page("views/results.py", title="Results", icon="📊"),
    ]
)


@st.fragment(run_every=3)
def activity() -> None:
    """What is running now, visible from every page."""
    job = jobs.active()
    if job:
        st.info(f"**Running:** {job.title}\n\n{jobs.describe_seconds(job.seconds)} so far", icon="⏳")
    else:
        st.caption("Nothing is running.")


with st.sidebar:
    activity()

page.run()
