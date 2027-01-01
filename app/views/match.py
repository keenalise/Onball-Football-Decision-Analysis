"""Explore a match: judge every decision and replay a better one."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from beyond_the_result.data import statsbomb as sb
from beyond_the_result.evaluation.match_scoring import (
    MatchInputError,
    load_corpus_match,
    score_match,
)
from beyond_the_result.evaluation.suggestions import needs_suggestion, suggestions
from beyond_the_result.evaluation.tactical_fouls import find_fouls, lead_up
from beyond_the_result.gui import charts, replay
from beyond_the_result.models.bundle import (
    BUNDLE_FILE,
    BundleError,
    default_bundle_dir,
    load_models,
)

ACTIONS = {"pass": "Pass", "carry": "Carry", "shoot": "Shot", "retain": "Keep the ball"}

st.title("Explore a match")
st.markdown("Choose a match, then click any row. You will see what happened, and what the player "
            "could have done instead.")


@st.cache_data
def matches() -> pd.DataFrame:
    return pd.DataFrame([vars(m) for m in sb.load_match_inventory()])


@st.cache_data(max_entries=4, show_spinner="Scoring every decision in this match…")
def scored(match_id: str, version: float) -> tuple[pd.DataFrame, pd.DataFrame, dict, str, pd.DataFrame]:
    """``version`` is the model file's timestamp, so retraining clears old scores."""
    source = load_corpus_match(match_id)
    models = load_models()
    result = score_match(source, models)
    fouls = find_fouls(match_id, source.events, source.frames)
    fouls = fouls[fouls["tactical"].astype(bool)]
    # The attackers' own view of the spot, turned round from the fouling team's.
    fouls = fouls.assign(
        path=[tuple(lead_up(f, source.events)) for _, f in fouls.iterrows()],
        danger=[models.xt.value_at((120 - f.x, 80 - f.y)) for f in fouls.itertuples()],
    )
    players = {k: f["freeze_frame"] for k, f in source.frames.items()}
    decisions = result.decisions.assign(improve=needs_suggestion(result.decisions))
    menus = {str(k): m for k, m in result.options.groupby("event_id", sort=False)}
    decisions["has_better"] = [
        bool(d["improve"] and len(suggestions(d, menus[d["event_id"]])))
        for _, d in decisions.iterrows()
    ]
    return decisions, result.options, players, source.note, fouls


@st.cache_data(max_entries=60, show_spinner="Making the video…")
def video(scenes: list[replay.Scene], _players: list[dict], event_id: str) -> tuple[bytes, str]:
    return replay.render(scenes, _players)


def show_video(scenes: list[replay.Scene], players: list[dict], event_id: str) -> None:
    try:
        data, kind = video(scenes, players, event_id)
    except replay.ReplayError as exc:
        st.warning(f"The video could not be made. {exc}")
        return
    if kind == "video/mp4":
        st.video(data, autoplay=True, loop=True, muted=True)
    else:
        st.image(data, width="stretch")
    st.download_button("Save this video", data, f"decision-{event_id[:8]}.{kind[-3:]}", kind,
                       icon="⬇️")
    st.caption("Only the ball and the player on it move. The data records where everyone stood at "
               "one moment, not how they moved afterwards.")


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
    decisions, options, frames, note, fouls = scored(match_id, stamp)
except (BundleError, MatchInputError, sb.StatsBombDataError) as exc:
    st.error(f"This match cannot be scored. {exc}")
    st.stop()

st.caption(f"ℹ️ About this match: {note}.")

FOUL = "Foul"
CHOICE = {True: "🟢 Good", False: "🔴 Poor"}


def chance(p: float) -> str:
    """A percentage that never claims certainty."""
    return "over 99%" if p > 0.99 else "under 1%" if p < 0.01 else f"{p:.0%}"


def result_of(row: pd.Series) -> str:
    if pd.isna(row["success"]):
        return "Unknown"
    if row["action_type"] == "shoot":
        return "Goal" if row["success"] else "No goal"
    return "Worked" if row["success"] else "Failed"


decisions = decisions.assign(
    rank=decisions["dq"].rank(pct=True),
    action=decisions["action_type"].map(ACTIONS),
    choice=(decisions["dq"] > 0).map(CHOICE),
    result=decisions.apply(result_of, axis=1),
)
listed = pd.concat(
    [decisions, fouls.assign(action=FOUL, choice="🟡 Tactical?", result="Free kick", improve=False,
                              has_better=False)]
    if len(fouls) else [decisions]
)
listed = listed.assign(
    clock=[f"{m:02d}:{s:02d}" for m, s in zip(listed["minute"], listed["second"], strict=True)]
).sort_values(["period", "minute", "second"], kind="stable")

SHOW = {
    "Has a better option": lambda d: d["has_better"],
    "Everything": lambda d: d["action"].notna(),
    "Poor choices": lambda d: d["choice"] == CHOICE[False],
    "Failed actions": lambda d: d["success"].eq(False),
    "Good choice, but it failed": lambda d: d["success"].eq(False) & (d["choice"] == CHOICE[True]),
    "Possible tactical fouls": lambda d: d["action"] == FOUL,
}
one, two, three = st.columns(3)
view = one.selectbox("Show", list(SHOW))
kind = two.selectbox("Action", ["All", *sorted(decisions["action"].unique())])
team = three.selectbox("Team", ["Both", *sorted(decisions["team_name"].dropna().unique())])
shown = listed[SHOW[view](listed)]
if kind != "All" and view != "Possible tactical fouls":
    shown = shown[shown["action"] == kind]
if team != "Both":
    shown = shown[shown["team_name"] == team]
if shown.empty:
    if view == "Possible tactical fouls":
        st.info("No possible tactical fouls were found here. They are rare: most matches have one or "
                "none. Try another match.")
    else:
        st.info("Nothing in this match fits these filters. Try another choice above.")
    st.stop()

table, detail = st.columns(2, gap="medium")
with table:
    st.markdown(f"**{len(shown):,} moments**, in match order")
    event = st.dataframe(
        shown[["clock", "action", "choice", "result", "player_name"]],
        column_config={
            "clock": st.column_config.TextColumn("Time", width=50),
            "action": st.column_config.TextColumn("Action", width=60),
            "choice": st.column_config.TextColumn("Choice", width=80, help="Was it a good idea?"),
            "result": st.column_config.TextColumn("Result", width=60, help="Did it work?"),
            "player_name": "Player",
        },
        hide_index=True, width="stretch", height=560,
        on_select="rerun", selection_mode=["single-row", "single-cell"],
        key=f"table-{match_id}-{view}-{kind}-{team}",
    )
    with st.expander("What do Choice and Result mean?"):
        st.markdown(
            "**Choice** is about the idea: was it better than what typical players would do here? "
            "**Result** is about what happened.\n\n"
            "They can disagree. A clever pass can fail, and a poor one can work by luck."
        )
# Clicking anywhere in a row counts, not only on its tick box.
rows = event.selection.rows or [row for row, _column in event.selection.cells]
played = shown.iloc[rows[0] if rows and rows[0] < len(shown) else 0]
people = frames.get(played["event_id"], [])


def show_foul(foul: pd.Series) -> None:
    card = foul["card"] if pd.notna(foul["card"]) else "No card"
    st.warning(
        "**Possible tactical foul.** It stopped "
        + ("a counter-attack." if foul["from_counter"] else
           f"an attack {foul['attack_seconds']:.0f} seconds after the ball was won."),
        icon="🟡",
    )
    scene = replay.Scene("The attack, stopped by a foul", foul["path"], replay.RED, "Foul",
                         names=("Fouling team", "Attacking team", "Attacker on the ball"),
                         direction="The fouling team attacks this way →")
    show_video([scene], [{**p, "actor": False} for p in people], foul["event_id"])
    a, b, c = st.columns(3)
    a.metric("Card", card)
    b.metric("Cover", int(foul["cover"]),
             help="The fouling team's outfield players the camera saw between the foul and their goal.")
    c.metric("Danger", f"{100 * foul['danger']:.1f}",
             help="Goals expected per 100 attacks that have the ball at this spot.")
    st.info(
        "**What else could they do?** The model cannot say. It learned from passes, shots and "
        "carries, not from defending. Weigh the danger against the free kick and the risk of a card.",
        icon="💡",
    )
    st.caption("The match data does not label tactical fouls. This one was found by a simple rule: a "
               "counter-attack, or a quick attack with few defenders behind the ball. It cannot know "
               "what the player intended.")


def show_decision(row: pd.Series) -> None:
    good, worked = row["dq"] > 0, row["success"]
    failed = pd.notna(worked) and not worked
    if good and failed:
        st.info("**Good choice, but it failed.** The idea was better than a typical one.", icon="🔵")
    elif good:
        st.success("**Good choice.** Better than what a typical player would do here.", icon="🟢")
    elif failed:
        st.error("**Poor choice, and it failed.** A typical player would do better here.", icon="🔴")
    else:
        st.warning("**It worked, but it was a poor choice.** A typical player would do better here."
                   if pd.notna(worked) else "**Poor choice.** A typical player would do better here.",
                   icon="🟠")

    menu = options[options["event_id"] == row["event_id"]]
    better = suggestions(row, menu) if row["improve"] else menu.head(0)
    start = (float(row["origin_x"]), float(row["origin_y"]))
    end = (float(row["end_x"]), float(row["end_y"])) if pd.notna(row["end_x"]) else start
    if end == start:  # dribbles record no end point
        end = (float(row["target_x"]), float(row["target_y"]))
    scenes = [
        replay.Scene(
            f"What happened: {row['action'].lower()}", (start, end),
            replay.RED if failed or not good else replay.GREEN, row["result"],
            carried=row["action_type"] == "carry",
        )
    ]
    if len(better):
        labels = {o.number: f"{o.number}. {describe(o, start)}" for o in better.itertuples()}
        pick = st.radio("**What to do instead**", list(labels),
                        format_func=labels.__getitem__, key=f"pick-{row['event_id']}")
        option = better[better["number"] == pick].iloc[0]
        scenes.append(
            replay.Scene(
                f"Better option: {ACTIONS[option['action_type']].lower()}",
                (start, (float(option["target_x"]), float(option["target_y"]))), replay.GREEN,
                f"{chance(option['p_success'])} chance", carried=option["action_type"] == "carry",
            )
        )
    elif row["improve"]:
        st.info("**No clearly better option to show.** Among the things typical players often do here, "
                "none scored clearly higher.", icon="💡")
    show_video(scenes, people, row["event_id"])
    if not row["has_frame"]:
        st.warning("The camera data for this moment is missing, so other players are not shown and "
                   "the score is less reliable.")
    compared = {"What the player did": (row["p_success"], row["q_value"])}
    if len(better):
        compared["The better option"] = (option["p_success"], option["q_value"])
    st.dataframe(
        pd.DataFrame(
            [
                {"": name, "Chance it works": chance(p), "Value": f"{100 * q:+.2f}"}
                for name, (p, q) in compared.items()
            ]
            + [{"": "A typical choice", "Chance it works": "–",
                "Value": f"{100 * row['reference_value']:+.2f}"}]
        ),
        hide_index=True, width="stretch",
    )
    st.caption("**Value** is the estimated goals gained per 100 such choices, after subtracting the "
               "danger if it fails. For a carry, \"works\" only means keeping the ball, so its chance "
               "is always high.")


def describe(option: object, start: tuple[float, float]) -> str:
    """An option in words: what, which way and how far."""
    dx, dy = option.target_x - start[0], option.target_y - start[1]  # type: ignore[attr-defined]
    metres = 0.9144 * (dx**2 + dy**2) ** 0.5
    if option.action_type == "shoot":  # type: ignore[attr-defined]
        return f"Shoot from {metres:.0f} m"
    if abs(dx) >= abs(dy):
        way = "forward" if dx > 0 else "back"
    else:
        way = "to the right" if dy > 0 else "to the left"
    verb = {"pass": "Pass", "carry": "Carry the ball"}[option.action_type]  # type: ignore[attr-defined]
    return f"{verb} {way}, {metres:.0f} m"


with detail:
    st.markdown(f"**{played['clock']} · {played['player_name']} ({played['team_name']}) · {played['action']}**")
    if played["action"] == FOUL:
        show_foul(played)
    else:
        show_decision(played)

if played["action"] != FOUL:
    with st.expander("What typical players would do here"):
        menu = options[options["event_id"] == played["event_id"]]
        others = charts.alternatives(menu)
        st.pyplot(charts.pitch_figure(played, others, people), width="stretch")
        st.caption("Orange arrow: what the player did. Dashed lines: what typical players would most "
                   "likely do, numbered from most likely.")
        st.dataframe(
            pd.DataFrame(
                {
                    "No.": others["number"],
                    "Option": others["action_type"].map(ACTIONS),
                    "How often typical players choose it": others["pi_ref"].map("{:.0%}".format),
                    "Chance it works": others["p_success"].map("{:.0%}".format),
                    "Value": (100 * others["q_value"]).map("{:+.2f}".format),
                }
            ),
            hide_index=True, width="stretch",
        )
st.info("Better options are estimates, not proof: nobody can know what would have happened. One "
        "match has too few decisions to rate or rank players.", icon="⚠️")
