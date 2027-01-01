"""Fouls that look tactical: stopping a fast attack with few defenders behind.

StatsBomb does not label tactical fouls, so this is a **rule**, not a model, and
every result must be worded as *possible*. The other team must have had the ball
in open play, and the foul must be an ordinary one (no handball, dive, penalty
and so on). It is then flagged when either holds:

* StatsBomb tagged the attack as a counter;
* the ball was won at most ``FAST_ATTACK_SECONDS`` earlier, the foul was in the
  fouling team's own half, and at most ``MAX_COVER`` of their visible outfield
  players were between it and their goal.

The card is deliberately not part of the rule, so it can be used to check it. A
first, looser version (any half, cover of 4) flagged about half of all fouls and
did not separate carded ones on held-out matches. This version was chosen on the
training matches only.

A foul gets no `DQ` and no suggested alternative. Fouls are outside the action
menu, so no fitted model says what would have happened without one.
"""

from __future__ import annotations

from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.evaluation.metrics import bootstrap_ci

FAST_ATTACK_SECONDS = 10.0
MAX_COVER = 3
HALFWAY = 60.0
OPEN_PLAY = frozenset({"Regular Play", "From Counter"})

COLUMNS = [
    "match_id", "event_id", "period", "minute", "second", "team_name", "player_name",
    "x", "y", "card", "from_counter", "attack_seconds", "cover", "tactical",
]


def _seconds(event: dict[str, Any]) -> float:
    hours, minutes, seconds = event["timestamp"].split(":")
    return 3600 * int(hours) + 60 * int(minutes) + float(seconds)


def cover_behind(event: dict[str, Any], frame: dict[str, Any]) -> int:
    """Visible outfield team-mates between the fouler and their own goal (x = 0)."""
    return sum(
        p["teammate"] and not p["actor"] and not p["keeper"]
        and p["location"][0] < event["location"][0]
        for p in frame["freeze_frame"]
    )


def find_fouls(
    match_id: str, events: list[dict[str, Any]], frames: dict[str, dict[str, Any]]
) -> pd.DataFrame:
    """Ordinary open-play fouls on the attacking team, with ``tactical`` marked.

    Fouls without a frame are left out: the defenders cannot be counted.
    """
    started: dict[tuple[int, int], float] = {}
    rows = []
    for event in events:
        if "possession" not in event or "timestamp" not in event:
            continue
        now = _seconds(event)
        began = started.setdefault((event["period"], event["possession"]), now)
        if event["type"]["name"] != "Foul Committed" or event["id"] not in frames:
            continue
        detail = event.get("foul_committed", {})
        if (
            event["possession_team"]["id"] == event["team"]["id"]
            or event["play_pattern"]["name"] not in OPEN_PLAY
            or detail.keys() & {"type", "penalty", "offensive"}
        ):
            continue
        counter = event["play_pattern"]["name"] == "From Counter"
        cover = cover_behind(event, frames[event["id"]])
        rows.append(
            {
                "match_id": match_id,
                "event_id": event["id"],
                "period": event["period"],
                "minute": event["minute"],
                "second": event["second"],
                "team_name": event["team"]["name"],
                "player_name": event.get("player", {}).get("name"),
                "x": float(event["location"][0]),
                "y": float(event["location"][1]),
                "card": detail.get("card", {}).get("name"),
                "from_counter": counter,
                "attack_seconds": now - began,
                "cover": cover,
                "tactical": counter
                or (
                    now - began <= FAST_ATTACK_SECONDS
                    and cover <= MAX_COVER
                    and event["location"][0] <= HALFWAY
                ),
            }
        )
    return pd.DataFrame(rows, columns=COLUMNS)


def lead_up(
    foul: pd.Series, events: list[dict[str, Any]], limit: int = 6
) -> list[tuple[float, float]]:
    """Where the attackers had the ball before the foul, seen from the fouling side.

    StatsBomb records each event with its own team attacking towards x = 120, so
    the attackers' positions are turned round to match the foul's.
    """
    index = next(i for i, e in enumerate(events) if e["id"] == foul["event_id"])
    possession = events[index]["possession"]
    attackers = events[index]["possession_team"]["id"]
    path: list[tuple[float, float]] = []
    for event in events[:index]:
        if (
            event.get("possession") == possession
            and event["team"]["id"] == attackers
            and event["type"]["name"] in {"Pass", "Carry", "Ball Receipt*", "Dribble", "Ball Recovery"}
            and "location" in event
        ):
            point = (120.0 - event["location"][0], 80.0 - event["location"][1])
            if not path or np.hypot(point[0] - path[-1][0], point[1] - path[-1][1]) > 1:
                path.append(point)
    return [*path[-limit:], (float(foul["x"]), float(foul["y"]))]


def check(fouls: pd.DataFrame, *, seed: int) -> dict[str, Any]:
    """Are flagged fouls carded more often? The rule never sees the card."""
    fouls = fouls.assign(
        carded=fouls["card"].notna().astype(float), tactical=fouls["tactical"].astype(bool)
    )
    rates = fouls.pivot_table(index="match_id", columns="tactical", values="carded").dropna()
    gaps = (rates[True] - rates[False]).to_numpy()
    low, high = bootstrap_ci(gaps, seed=seed)
    return {
        "fouls": len(fouls),
        "matches": int(fouls["match_id"].nunique()),
        "possible_tactical": int(fouls["tactical"].sum()),
        "card_rate_tactical": float(fouls.loc[fouls["tactical"], "carded"].mean()),
        "card_rate_other": float(fouls.loc[~fouls["tactical"], "carded"].mean()),
        "matches_with_both_kinds": len(rates),
        "within_match_gap": float(gaps.mean()),
        "within_match_gap_ci": [low, high],
    }
