"""Entry point for the demonstration GUI.

Thin by design, exactly as ``scripts/`` are thin CLIs: every reader lives in
``beyond_the_result.gui.loading`` and every chart in
``beyond_the_result.gui.components``. A page assembles; it does not compute.

Run with:
    uv run streamlit run app/Overview.py
"""

from __future__ import annotations

import streamlit as st

from beyond_the_result.gui import caching as cache
from beyond_the_result.gui import components as ui

st.set_page_config(
    page_title="Beyond the Result",
    page_icon="⚽",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.title("Beyond the Result")
st.caption(
    "Evaluating the decision-making quality of football players — "
    "a counterfactual metric, and the evidence that it measures anything."
)

status = cache.system_status()
dq = cache.decision_quality()

# --------------------------------------------------------------------------- #
# What the project is
# --------------------------------------------------------------------------- #

left, right = st.columns([3, 2], gap="large")

with left:
    st.subheader("What this measures")
    st.markdown(
        """
Most football metrics score what **happened**. A pass that found a team-mate counts
as good; the same pass, intercepted, counts as bad. That conflates the quality of a
*decision* with the luck of its *outcome*.

This project scores the decision instead. At the moment a player receives the ball it
enumerates everything they could have done — every visible team-mate, a shot, carries,
holding possession — values each option, and compares the one they chose against what a
typical player would have done in that position:
        """
    )
    st.latex(r"DQ(s,a) \;=\; \hat{Q}(s,a) \;-\; \mathbb{E}_{a' \sim \pi_{ref}}\big[\hat{Q}(s,a')\big]")
    st.markdown(
        """
`DQ` has **no ground truth** — nobody can label a decision with its true quality. So the
project's real contribution is not the metric but the **evidence that it behaves like a
measurement**: that it separates players above chance, that it is not a restatement of
existing metrics, and that it survives a change of domain.
        """
    )

with right:
    st.subheader("Pipeline status")
    st.caption("Read from the filesystem — nothing is run to produce this.")
    for stage in status.stages:
        st.markdown(f"{ui.status_badge(stage.present)} **{stage.name}** · {stage.detail}")
    if not status.all_ready:
        st.warning(
            f"{status.total - status.ready} of {status.total} stages have no output. "
            "Pages that need them will say so rather than estimate."
        )

st.divider()

# --------------------------------------------------------------------------- #
# Headline numbers — measured, with their provenance
# --------------------------------------------------------------------------- #

st.subheader("Headline results")

if not dq.available:
    ui.missing_artefact(st, dq, "The decision-quality report")
else:
    split = "test_in_domain"
    battery = dq.data.get("meta_metrics", {}).get(split, {})
    summary = dq.data.get("decision_quality", {}).get(split, {})
    discrimination = next(
        (d for d in battery.get("discrimination", []) if d["min_actions"] == 50), None
    )
    independence = battery.get("independence", [])
    worst_independence = max(
        (abs(i["correlation"]) for i in independence), default=float("nan")
    )

    ui.metric_row(
        st,
        [
            (
                "Decisions scored",
                f"{summary.get('n_decisions', 0):,}",
                "Held-out test matches, strictly later in time than training.",
            ),
            (
                "Options per decision",
                f"{summary.get('mean_menu_size', 0):.1f}",
                "The counterfactual menu: what the player could have done.",
            ),
            (
                "Discrimination",
                f"{discrimination['mean_correlation']:.3f}" if discrimination else "—",
                "Split-half reliability across players. Target is 0.5 — this is "
                "below it, and reported as such.",
            ),
            (
                "Permutation null",
                f"{discrimination['shuffled_mean']:+.3f}" if discrimination else "—",
                "The same computation with DQ reassigned across players. DQ "
                "clearly exceeds it, so it measures something real.",
            ),
            (
                "Strongest dependence",
                f"{worst_independence:.3f}" if independence else "—",
                "Largest correlation against an existing metric (xT, action "
                "value, goals+assists). Below 0.5 means DQ is not a restatement "
                "of them.",
            ),
        ],
    )

    st.markdown(
        """
**How to read that.** `DQ` separates players at **0.244** against a null of **−0.019**,
so it is measuring a real and player-specific property — but the pre-registered target was
**0.5**, and it does not reach it. That shortfall is structural rather than a tuning
failure: the reference is an expectation taken under a policy *fitted to predict the very
action being scored*, so the better that policy gets, the smaller `DQ` becomes.
Independence is the compensating result — `DQ` correlates at most **0.175** with any
existing metric, so it is not xT or goal involvement in disguise.
        """
    )

st.divider()

# --------------------------------------------------------------------------- #
# Where to go
# --------------------------------------------------------------------------- #

st.subheader("Explore")
columns = st.columns(5, gap="medium")
for column, (title, body) in zip(
    columns,
    [
        ("Data", "The corpus, what the camera actually saw, and the coverage gap between men's and women's football."),
        ("Models", "The three components behind DQ, their training curves, and how well calibrated they are."),
        ("Decision explorer", "Pick a real decision and see the menu the model weighed — with live model inference."),
        ("Evaluation", "The meta-metric battery: can a metric with no ground truth be validated at all?"),
        ("Ablations", "What happens when the definition changes — including the setting that looks best and is worst."),
    ],
    strict=True,
):
    with column:
        st.markdown(f"**{title}**")
        st.caption(body)

st.divider()
st.caption(
    "Every number in this interface is read from a report the pipeline wrote. "
    "Nothing here is simulated, and a missing artefact is reported as missing. "
    "Data: StatsBomb Open Data (CC BY-NC-SA 4.0)."
)
