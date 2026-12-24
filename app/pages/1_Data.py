"""The corpus, and what the camera actually saw."""

from __future__ import annotations

import altair as alt
import pandas as pd
import streamlit as st

from beyond_the_result.gui import caching as cache
from beyond_the_result.gui import components as ui

st.set_page_config(page_title="Data · Beyond the Result", page_icon="⚽", layout="wide")
st.title("Data")
st.caption(
    "425 matches of StatsBomb Open Data. The binding requirement is opponent "
    "positions at the instant of the action — which is why this corpus, and not "
    "a larger one."
)

candidates = cache.build_manifest("candidate_dataset_build")
player_sets = cache.build_manifest("player_set_build")

# --------------------------------------------------------------------------- #
# Why this corpus
# --------------------------------------------------------------------------- #

st.subheader("Why this corpus and not a bigger one")
st.markdown(
    """
The model's input is a **set of players at one instant**. Scoring an alternative a player
*didn't* take requires knowing where the opponents were — so event data alone is not
enough, however much of it there is.

That single requirement eliminated most open football data. Wyscout's Pappalardo release
has roughly four times the events and no freeze frames; Impect has 306 matches and no
opponent coordinates. StatsBomb 360 is the only large open corpus that carries them, and
it costs 3,809 of StatsBomb's own matches, which have events but no frames.
    """
)

st.divider()

# --------------------------------------------------------------------------- #
# What was built
# --------------------------------------------------------------------------- #

st.subheader("Derived datasets")

if not candidates.available:
    ui.missing_artefact(st, candidates, "The candidate dataset manifest")
else:
    data = candidates.data
    ui.metric_row(
        st,
        [
            ("Decisions", f"{data['total_decisions']:,}", "On-ball actions with a menu built."),
            ("Candidate rows", f"{data['total_rows']:,}", "One row per (decision, alternative)."),
            (
                "Options per decision",
                f"{data['mean_candidates_per_decision']:.2f}",
                "Team-mates, a shot, carries, and holding possession.",
            ),
            (
                "No freeze frame",
                f"{data['decisions_without_frame']:,}",
                "Carried as a covariate, not dropped — the model is told how much "
                "the camera saw.",
            ),
        ],
    )

    rows = [
        {
            "split": k,
            "matches": data["matches_by_split"][k],
            "decisions": data["decisions_by_split"][k],
            "candidate rows": data["rows_by_split"][k],
        }
        for k in sorted(data["rows_by_split"])
    ]
    frame = pd.DataFrame(rows)
    frame["split"] = frame["split"].map(
        lambda s: {
            "train": "Train",
            "validation": "Validation",
            "test_in_domain": "Test — in-domain",
            "test_cross_domain": "Test — cross-domain",
        }.get(s, s)
    )
    st.dataframe(frame, hide_index=True, width="stretch")
    st.caption(
        "Splits are **by match and strictly chronological** — the in-domain test set is "
        "later in time than everything trained on. An earlier design leaked: World Cup "
        "2022 training data ran to December while Ligue 1 22/23 validation began in "
        "August, and the two competitions overlap. A leakage test caught it."
    )

st.divider()

# --------------------------------------------------------------------------- #
# Partial observability — the project's defining limitation
# --------------------------------------------------------------------------- #

st.subheader("What the camera actually saw")
st.markdown(
    """
This is the project's defining constraint, and it is measured rather than assumed.
StatsBomb's 360 frames come from broadcast footage, so they capture only the part of the
pitch the camera was pointed at.
    """
)

if player_sets.available:
    data = player_sets.data
    means = data.get("mean_players_per_decision", {})
    ui.metric_row(
        st,
        [
            ("Decisions with a frame", f"{data['total_decisions']:,}", None),
            (
                "Players seen (train)",
                f"{means.get('train', 0):.2f}",
                "Of 22 on the pitch. Includes team-mates and the actor.",
            ),
            (
                "Players seen (cross-domain)",
                f"{means.get('test_cross_domain', 0):.2f}",
                "Women's football — systematically less well covered.",
            ),
            (
                "Frameless decisions",
                f"{data['decisions_without_frame']:,}",
                "No 360 data. Recorded as a covariate so models can condition on "
                "their own uncertainty.",
            ),
        ],
    )

    frame = pd.DataFrame(
        [{"split": k, "players seen": v} for k, v in sorted(means.items())]
    )
    chart = (
        ui.base_chart(frame, height=220)
        .mark_bar(color=ui.SERIES_ORDER[0], cornerRadiusEnd=4)
        .encode(
            x=alt.X("players seen:Q", title="mean players visible per decision"),
            y=alt.Y("split:N", sort="-x", title=None),
            tooltip=["split", "players seen"],
        )
    )
    st.altair_chart(ui.apply_chrome(chart), width="stretch")
else:
    ui.missing_artefact(st, player_sets, "The player-set manifest")

st.warning(
    """
**A coverage gap that is an ethical finding, not a footnote.**
Women's matches are covered measurably worse — **7.11** opponents visible on average
against **8.33** for men's, and **23.7%** of their frames see fewer than six against
**11.3%**. Any metric applied across both is therefore *differentially noisy*. Reporting
that difference as a difference in football, rather than a difference in camera coverage,
would be a real harm — so the cross-domain analysis matches on visibility before
comparing anything.
    """
)

st.divider()
st.caption(
    "Source: `data/metadata/*.json`, written by `scripts/build_dataset.py` and "
    "`scripts/build_player_sets.py`. Data: StatsBomb Open Data (CC BY-NC-SA 4.0)."
)
