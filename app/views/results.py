"""Results: the main findings in plain language, read from the saved reports."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from beyond_the_result.config import paths
from beyond_the_result.gui import charts

SPLIT = "test_in_domain"
MODELS = {
    "base_rate": "Always guess the average",
    "logistic_regression": "Logistic regression",
    "gradient_boosting": "Gradient boosting",
    "padded_mlp": "Basic neural network",
    "deep_sets": "Deep Sets network",
    "vcse": "Attention network (VCSE)",
}
FIGURES = {
    "fig01_xt_surface": "How dangerous each part of the pitch is",
    "fig02_reliability": "Do predicted chances match what happened?",
    "fig03_ablation_frontier": "What changes when a scoring rule changes",
    "fig04_visibility_degradation": "Accuracy when the camera sees fewer players",
    "fig05_discrimination_curve": "Reliability with more decisions per player",
    "fig06_cross_domain": "Men's and women's matches compared",
    "fig07_paired_comparisons": "Which model differences are real",
}


def report(*parts: str) -> dict[str, Any] | None:
    """A saved report, or None with a message saying which step makes it."""
    path = Path(paths.reports, *parts)
    try:
        return json.loads(path.read_text())
    except (OSError, ValueError):
        st.info(f"Not available yet: `reports/{'/'.join(parts)}` is missing or unreadable. "
                "Open **Run steps** to create it.")
        return None


st.title("Results")
st.markdown("What the project has found so far. Every number comes from your saved results.")

st.header("1. Can we trust the decision score?")
if dq := report("decision_quality", "decision_quality.json"):
    battery = dq["meta_metrics"][SPLIT]
    main = next((d for d in battery["discrimination"] if d["min_actions"] == 50), None)
    if main:
        met = main["meets_target_0_5"]
        st.markdown(
            f"**{'Yes, it meets the target.' if met else 'Not enough to rate players yet.'}** "
            "Each player's decisions were split into two halves. If the score is reliable, both "
            f"halves should agree. Agreement was **{main['mean_correlation']:.2f}**, against a "
            "target of 0.50."
        )
        st.altair_chart(
            charts.bars(
                pd.DataFrame({"item": ["Decision score", "Random shuffle"],
                              "value": [main["mean_correlation"], main["shuffled_mean"]]}),
                label="item", value="value", highlight="Decision score",
                axis_title="Agreement (1 = perfect)", value_format=".2f",
                target=0.5, target_label="Target", domain=(-0.05, 0.6),
            ),
            width="stretch",
        )
    names = {"xt_added": "Moving the ball somewhere dangerous",
             "q_value_metric": "Raw value of the action",
             "goals_assists_per_90": "Goals and assists"}
    st.markdown("**Does it measure something new?** Values near 0 mean it is not a copy of an "
                "existing statistic. The project's limit is 0.50.")
    st.altair_chart(
        charts.bars(
            pd.DataFrame([{"item": names.get(i["against"], i["against"]),
                           "value": abs(i["correlation"])} for i in battery["independence"]]),
            label="item", value="value", axis_title="Similarity (0 = unrelated)",
            value_format=".2f", target=0.5, target_label="Limit", domain=(0, 0.6),
        ),
        width="stretch",
    )

st.header("2. Which model predicts passes best?")
if ladder := report("set_models", "set_model_results.json"):
    entries = [*ladder["baselines"], *ladder["models"].values()]
    st.markdown("Each model predicted whether a pass would succeed in matches it had never seen. "
                "**Shorter bars are better.**")
    st.altair_chart(
        charts.bars(
            pd.DataFrame([{"item": MODELS.get(m["name"], m["name"]),
                           "value": m["reports"][SPLIT]["brier"]} for m in entries]),
            label="item", value="value", axis_title="Error (Brier score, lower is better)",
            value_format=".4f", domain=(0, 0.15),
        ),
        width="stretch",
    )
    gap = next((c for c in ladder["comparisons"] if c["split"] == SPLIT
                and c["incumbent"] == "gradient_boosting" and c["challenger"] == "vcse"), None)
    if gap:
        clear = gap["ci_high"] < 0 or gap["ci_low"] > 0
        st.markdown(
            f"The attention network's error differs from gradient boosting's by "
            f"**{gap['delta_brier']:+.4f}** (95% range {gap['ci_low']:+.4f} to "
            f"{gap['ci_high']:+.4f}). "
            + ("The range excludes zero, so this is unlikely to be luck, though it is small."
               if clear else "The range includes zero, so this could be luck.")
        )
    st.caption("The decision score uses gradient boosting, not the neural networks.")

st.header("3. Does it work on women's football?")
if cross := report("cross_domain", "cross_domain.json"):
    score, passes = cross["metrics"]["dq"], cross["metrics"]["p_success"]
    st.markdown(
        ("**The decision score differs** between the men's and women's matches. "
         if score["gap_is_significant"] else
         "**The decision score shows no detectable difference** between the men's and women's "
         "matches. ")
        + ("The estimated pass and shot success does differ, so do not compare those numbers "
           "between them." if passes["gap_is_significant"] else "")
    )
    st.caption(
        f"The camera saw {score['reference_mean_visible_opponents']:.1f} opponents on average in "
        f"the men's matches and {score['target_mean_visible_opponents']:.1f} in the women's. That "
        "is a difference in the data, not in the football."
    )

st.header("Thesis figures")
found = [(paths.figures / f"{k}.png", v) for k, v in FIGURES.items()]
found = [(p, v) for p, v in found if p.is_file()]
if found:
    captions = {v: p for p, v in found}
    choice = st.selectbox("Choose a figure", list(captions))
    st.image(str(captions[choice]), width=900)
else:
    st.info("No figures yet. Run **Draw the figures** to create them.")

st.caption("Match data: StatsBomb Open Data.")
