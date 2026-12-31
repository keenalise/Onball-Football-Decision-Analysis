"""Explore a match: score it with the saved models and look at any decision."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from beyond_the_result.data import statsbomb as sb
from beyond_the_result.evaluation.match_scoring import (
    MatchInputError,
    load_corpus_match,
    score_match,
)
from beyond_the_result.gui import charts
from beyond_the_result.models.bundle import (
    BUNDLE_FILE,
    BundleError,
    default_bundle_dir,
    load_models,
)

ACTIONS = {"pass": "Pass", "carry": "Carry", "shoot": "Shot", "retain": "Keep the ball"}

st.title("Explore a match")
st.markdown("Choose a match, then click any row to see that decision on the pitch.")


@st.cache_data
def matches() -> pd.DataFrame:
    return pd.DataFrame([vars(m) for m in sb.load_match_inventory()])


@st.cache_data(max_entries=4, show_spinner="Scoring every decision in this match…")
def scored(match_id: str, version: float) -> tuple[pd.DataFrame, pd.DataFrame, dict, str]:
    """``version`` is the model file's timestamp, so retraining clears old scores."""
    source = load_corpus_match(match_id)
    result = score_match(source, load_models())
    players = {k: f["freeze_frame"] for k, f in source.frames.items()}
    return result.decisions, result.options, players, source.note


bundle = default_bundle_dir() / BUNDLE_FILE
if not bundle.is_file():
    st.warning("The scoring models have not been trained yet. Run **Score every decision** first.")
    st.page_link("views/run.py", label="Go to Run steps", icon="▶️")
    st.stop()

try:
    inventory = matches()
except sb.StatsBombDataError as exc:
    st.error(f"The match data could not be read. {exc}")
    st.stop()

inventory = inventory.assign(tournament=inventory["competition"] + " " + inventory["season"])
tournaments = (
    inventory.groupby("tournament")["date"].max().sort_values(ascending=False).index.tolist()
)
left, right = st.columns(2)
default = tournaments.index("UEFA Euro 2024") if "UEFA Euro 2024" in tournaments else 0
tournament = left.selectbox("Competition", tournaments, index=default)
choices = inventory[inventory["tournament"] == tournament].sort_values("date", ascending=False)
names = {m.match_id: f"{m.home} v {m.away} ({m.date})" for m in choices.itertuples()}
match_id = right.selectbox("Match", list(names), format_func=names.__getitem__)

try:
    stamp = bundle.stat().st_mtime
    decisions, options, frames, note = scored(match_id, stamp)
except (BundleError, MatchInputError, sb.StatsBombDataError) as exc:
    st.error(f"This match cannot be scored. {exc}")
    st.stop()

st.caption(f"ℹ️ About this match: {note}.")

decisions = decisions.assign(
    rank=decisions["dq"].rank(pct=True),
    clock=[f"{m:02d}:{s:02d}" for m, s in zip(decisions["minute"], decisions["second"], strict=True)],
    action=decisions["action_type"].map(ACTIONS),
    verdict=["🟢 Better" if v > 0 else "🔴 Worse" for v in decisions["dq"]],
)

one, two, three = st.columns(3)
kind = one.selectbox("Action", ["All", *sorted(decisions["action"].unique())])
team = two.selectbox("Team", ["Both", *sorted(decisions["team_name"].dropna().unique())])
rating = three.selectbox("Compared with typical", ["All", "🟢 Better", "🔴 Worse"])
shown = decisions
if kind != "All":
    shown = shown[shown["action"] == kind]
if team != "Both":
    shown = shown[shown["team_name"] == team]
if rating != "All":
    shown = shown[shown["verdict"] == rating]
if shown.empty:
    st.info("No decisions match these filters.")
    st.stop()

table, picture = st.columns([2, 3], gap="medium")
with table:
    st.markdown(f"**{len(shown):,} decisions**, in match order")
    event = st.dataframe(
        shown[["clock", "verdict", "action", "player_name"]],
        column_config={
            "clock": st.column_config.TextColumn("Time", width=55),
            "action": st.column_config.TextColumn("Action", width=60),
            "player_name": "Player",
            "verdict": st.column_config.TextColumn("Choice", width=85, help="Compared with a typical player"),
        },
        hide_index=True, width="stretch", height=470,
        on_select="rerun", selection_mode=["single-row", "single-cell"],
        key=f"table-{match_id}-{kind}-{team}-{rating}",
    )
# Clicking anywhere in a row counts, not only on its tick box.
rows = event.selection.rows or [row for row, _column in event.selection.cells]
played = shown.iloc[rows[0] if rows and rows[0] < len(shown) else 0]
menu = options[options["event_id"] == played["event_id"]]
others = charts.alternatives(menu)

with picture:
    st.markdown(f"**{played['clock']} · {played['player_name']} · {played['action']}**")
    st.pyplot(
        charts.pitch_figure(played, others, frames.get(played["event_id"], [])), width="stretch"
    )
    st.caption(
        "Orange arrow: what the player did. Dashed lines: the options a typical player would "
        "most likely choose, numbered from most likely."
    )
    if not played["has_frame"]:
        st.warning("The camera data for this moment is missing, so team-mates are not shown and "
                   "the score is less reliable.")

if played["dq"] > 0:
    st.success(f"**Better than a typical choice.** It scored higher than {played['rank']:.0%} of "
               "decisions in this match.", icon="🟢")
else:
    st.error(f"**Worse than a typical choice.** It scored lower than {1 - played['rank']:.0%} of "
             "decisions in this match.", icon="🔴")

a, b, c = st.columns(3)
a.metric("Chance it would work", f"{played['p_success']:.0%}",
         help="The model's estimate before knowing what happened.")
b.metric("Value of this choice", f"{100 * played['q_value']:+.2f}",
         help="Estimated goals gained per 100 such choices, after subtracting the danger if it fails.")
c.metric("Value of a typical choice", f"{100 * played['reference_value']:+.2f}",
         help="The same measure, averaged over what typical players would do here.")

st.markdown("**The likeliest alternatives**")
st.dataframe(
    pd.DataFrame(
        {
            "No.": others["number"],
            "Option": others["action_type"].map(ACTIONS),
            "How often typical players choose it": others["pi_ref"].map("{:.0%}".format),
            "Chance it would work": others["p_success"].map("{:.0%}".format),
            "Value": (100 * others["q_value"]).map("{:+.2f}".format),
        }
    ),
    hide_index=True, width="stretch",
)
st.info("These are estimates about single moments. One match has too few decisions to rate or "
        "rank players.", icon="⚠️")
