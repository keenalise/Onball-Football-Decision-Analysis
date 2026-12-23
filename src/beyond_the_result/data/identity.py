"""Player identity and minutes -- for **aggregation only**, never as a feature.

AGENTS.md §2.4 forbids player identity in the feature set, and the reason is not
squeamishness: a model that learns "elite players complete passes" and is then
used to rate elite players highly is circular, and would produce a convincing
ranking that measures reputation. The candidate dataset therefore carries no
player column at all.

But the Franks et al. (2016) battery is *defined* at player level -- split a
player's actions in half, correlate across players, track a player between
seasons. Identity has to enter somewhere. The rule AGENTS.md actually states is
that it "enters only at aggregation", so this module exists to make that
boundary physical rather than a matter of discipline:

- it lives in its own table, keyed by ``(match_id, event_id)``;
- it is joined to `DQ` **after** scoring, never to features before it;
- :data:`IDENTITY_COLUMNS` is asserted disjoint from ``FEATURE_COLUMNS`` by a
  test, so a future edit cannot quietly leak one into the other.

It also supplies the realised-outcome baseline (Tier 0 in CONTEXT.md §12): goals
and assists per 90 minutes. Minutes come from the lineup files' ``positions``
entries rather than being approximated from event timestamps, because a
substitute's first and last touch understate their time on the pitch.
"""

from __future__ import annotations

import json
import logging
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

import pandas as pd

from beyond_the_result.config import paths
from beyond_the_result.data import statsbomb as sb

logger = logging.getLogger(__name__)

#: Columns this module produces. Asserted disjoint from the feature set.
IDENTITY_COLUMNS: tuple[str, ...] = (
    "player_id",
    "player_name",
    "position",
    "team_id",
    "team_name",
)

#: Minutes in a full match, used for the per-90 normalisation.
FULL_MATCH_MINUTES: float = 90.0

#: A player must clear this to enter a per-90 table; below it the rate is
#: dominated by its own denominator.
MIN_MINUTES_FOR_RATE: float = 270.0


class LineupUnavailableError(RuntimeError):
    """A match has no lineup file, so minutes cannot be computed."""


@dataclass(frozen=True)
class ActionIdentity:
    """Who performed one on-ball action."""

    match_id: str
    event_id: str
    player_id: str
    player_name: str
    position: str
    team_id: str
    team_name: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "event_id": self.event_id,
            "player_id": self.player_id,
            "player_name": self.player_name,
            "position": self.position,
            "team_id": self.team_id,
            "team_name": self.team_name,
        }


def identity_for(event: dict[str, Any], match_id: str) -> ActionIdentity | None:
    """Identity of the actor, or None when the event names no player."""
    player = event.get("player")
    if not player or player.get("id") is None:
        return None
    team = event.get("team") or {}
    return ActionIdentity(
        match_id=match_id,
        event_id=event["id"],
        player_id=str(player["id"]),
        player_name=str(player.get("name", "")),
        position=str((event.get("position") or {}).get("name", "")),
        team_id=str(team.get("id", "")),
        team_name=str(team.get("name", "")),
    )


def iter_identities(
    events: list[dict[str, Any]], match_id: str
) -> Iterator[ActionIdentity]:
    """Identities for every on-ball action in a match."""
    for event, _frame in sb.iter_on_ball_actions(events):
        identity = identity_for(event, match_id)
        if identity is not None:
            yield identity


def load_identity_table(matches: list[sb.MatchRef]) -> pd.DataFrame:
    """Identity rows for every on-ball action in the given matches.

    Streams one match at a time, like every other full-corpus pass.
    """
    rows: list[dict[str, Any]] = []
    for match, events, _frames in sb.iter_matches(matches, with_frames=False):
        rows.extend(i.as_dict() for i in iter_identities(events, match.match_id))
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Minutes played
# --------------------------------------------------------------------------- #


def parse_clock(value: str | None) -> float | None:
    """Convert a StatsBomb ``"MM:SS"`` clock string to minutes."""
    if not value:
        return None
    parts = value.split(":")
    try:
        minutes = float(parts[0])
        seconds = float(parts[1]) if len(parts) > 1 else 0.0
    except (ValueError, IndexError):
        return None
    return minutes + seconds / 60.0


def minutes_from_positions(
    positions: list[dict[str, Any]], match_minutes: float = FULL_MATCH_MINUTES
) -> float:
    """Minutes a player was on the pitch, from their ``positions`` entries.

    ``to: null`` means "still on at the final whistle", so it resolves to the
    match length rather than to zero. A player with no positions played none.
    """
    total = 0.0
    for spell in positions or []:
        start = parse_clock(spell.get("from"))
        if start is None:
            continue
        end = parse_clock(spell.get("to"))
        if end is None:
            end = match_minutes
        total += max(0.0, end - start)
    return total


def load_minutes(match_id: str) -> dict[str, float]:
    """Minutes played per player id for one match."""
    path = paths.statsbomb / "lineups" / f"{match_id}.json"
    if not path.is_file():
        raise LineupUnavailableError(f"{path} is missing")
    teams = json.loads(path.read_text())
    out: dict[str, float] = {}
    for team in teams:
        for player in team.get("lineup", []):
            if player.get("player_id") is None:
                continue
            out[str(player["player_id"])] = minutes_from_positions(
                player.get("positions", [])
            )
    return out


# --------------------------------------------------------------------------- #
# Realised outcome -- the Tier 0 straw-man baseline
# --------------------------------------------------------------------------- #


@dataclass
class RealisedOutcome:
    """Goals, assists and minutes for one player across a set of matches."""

    player_id: str
    player_name: str = ""
    goals: int = 0
    assists: int = 0
    minutes: float = 0.0
    actions: int = 0

    @property
    def goals_assists_per_90(self) -> float:
        if self.minutes <= 0:
            return 0.0
        return (self.goals + self.assists) * FULL_MATCH_MINUTES / self.minutes

    def as_dict(self) -> dict[str, Any]:
        return {
            "player_id": self.player_id,
            "player_name": self.player_name,
            "goals": self.goals,
            "assists": self.assists,
            "minutes": round(self.minutes, 1),
            "actions": self.actions,
            "goals_assists_per_90": round(self.goals_assists_per_90, 6),
        }


def realised_outcomes(matches: list[sb.MatchRef]) -> pd.DataFrame:
    """Goals + assists per 90 for every player in the given matches.

    The straw-man baseline the whole project argues against: it rewards
    *finishing* and *being in attacking positions*, and says nothing about
    whether a decision was good. Experiment H2 predicts `DQ` correlates poorly
    with it; a high correlation would be a negative result for the thesis.

    Matches without a lineup file contribute events but no minutes, and are
    counted in the returned frame's ``attrs`` rather than silently skewing the
    denominator.
    """
    tally: dict[str, RealisedOutcome] = {}
    missing_lineups: list[str] = []

    for match, events, _frames in sb.iter_matches(matches, with_frames=False):
        try:
            minutes = load_minutes(match.match_id)
        except LineupUnavailableError:
            missing_lineups.append(match.match_id)
            minutes = {}

        for player_id, played in minutes.items():
            tally.setdefault(player_id, RealisedOutcome(player_id=player_id))
            tally[player_id].minutes += played

        for event in events:
            player = event.get("player") or {}
            if player.get("id") is None:
                continue
            player_id = str(player["id"])
            record = tally.setdefault(
                player_id, RealisedOutcome(player_id=player_id)
            )
            if not record.player_name:
                record.player_name = str(player.get("name", ""))
            type_name = event["type"]["name"]
            if type_name in sb.ON_BALL_TYPES:
                record.actions += 1
            if type_name == "Shot":
                if (event.get("shot") or {}).get("outcome", {}).get("name") == "Goal":
                    record.goals += 1
            elif type_name == "Pass" and (event.get("pass") or {}).get("goal_assist"):
                record.assists += 1

    frame = pd.DataFrame([r.as_dict() for r in tally.values()])
    frame.attrs["matches_without_lineups"] = missing_lineups
    return frame
