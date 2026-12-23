"""Outcome labels for observed on-ball actions.

**Everything in this module is post-action information.** That makes it valid as
a training *label* and forbidden as a model *feature* (AGENTS.md §2.4). The
separation is physical: labels live in their own table, keyed by
``(match_id, event_id)``, and are joined to the candidate features only for the
one candidate marked ``observed``.

Success is defined per action type, because the four types mean different things:

==========  =========================================================
Pass        the ball reached a teammate
Shot        the ball went in
Dribble     the player kept the ball past the opponent
Carry       the team still had the ball at the end of the carry
==========  =========================================================

A StatsBomb schema trap worth stating plainly: **the ``outcome`` field is omitted
when a pass is completed.** Treating "no outcome key" as missing data would
invert the label on 82% of passes.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from beyond_the_result.features.action_menu import ActionType

#: Pass outcomes that count as failure. Anything else (including absence) is success.
FAILED_PASS_OUTCOMES: frozenset[str] = frozenset(
    {"Incomplete", "Out", "Pass Offside", "Injury Clearance", "Unknown"}
)

#: Dribble outcomes that count as success.
SUCCESSFUL_DRIBBLE_OUTCOMES: frozenset[str] = frozenset({"Complete"})


@dataclass(frozen=True)
class ActionOutcome:
    """What actually happened after one observed on-ball action."""

    match_id: str
    event_id: str
    action_type: ActionType
    #: Whether the action achieved its purpose. None when undefined for the type.
    success: bool | None
    #: Shots only. None for every other action type.
    is_goal: bool | None
    #: StatsBomb's own xG for the shot. A *reference* value for comparison, never
    #: an input to our own models.
    statsbomb_xg: float | None
    #: Where the ball ended up.
    end_x: float | None
    end_y: float | None

    def as_dict(self) -> dict[str, Any]:
        return {
            "match_id": self.match_id,
            "event_id": self.event_id,
            "action_type": self.action_type.value,
            "success": self.success,
            "is_goal": self.is_goal,
            "statsbomb_xg": self.statsbomb_xg,
            "end_x": self.end_x,
            "end_y": self.end_y,
        }


def _end_location(raw: Any) -> tuple[float | None, float | None]:
    if isinstance(raw, list | tuple) and len(raw) >= 2:
        return float(raw[0]), float(raw[1])
    return None, None


def pass_success(event: dict[str, Any]) -> bool:
    """True when a pass reached a teammate.

    StatsBomb omits ``pass.outcome`` on completed passes, so absence means
    success. This is the single easiest label in the project to get backwards.
    """
    outcome = event.get("pass", {}).get("outcome")
    if outcome is None:
        return True
    return outcome.get("name") not in FAILED_PASS_OUTCOMES


def shot_is_goal(event: dict[str, Any]) -> bool:
    """True when a shot was scored."""
    return event.get("shot", {}).get("outcome", {}).get("name") == "Goal"


def dribble_success(event: dict[str, Any]) -> bool:
    """True when a dribble beat the opponent."""
    name = event.get("dribble", {}).get("outcome", {}).get("name")
    return name in SUCCESSFUL_DRIBBLE_OUTCOMES


def carry_success(event: dict[str, Any], next_event: dict[str, Any] | None) -> bool | None:
    """True when the carrying team still had the ball immediately afterwards.

    StatsBomb carries have no outcome field, so retention has to be read from the
    following event. Returns None at the end of a match, where there is no next
    event to read and inventing a value would be a guess.
    """
    if next_event is None:
        return None
    return next_event.get("possession_team", {}).get("id") == event.get("possession_team", {}).get(
        "id"
    )


def outcome_for(
    event: dict[str, Any],
    match_id: str,
    next_event: dict[str, Any] | None = None,
) -> ActionOutcome | None:
    """Extract the outcome of one on-ball event, or None if it is not on-ball."""
    type_name = event["type"]["name"]
    success: bool | None = None
    is_goal: bool | None = None
    xg: float | None = None
    end_x = end_y = None

    if type_name == "Pass":
        action_type = ActionType.PASS
        success = pass_success(event)
        end_x, end_y = _end_location(event.get("pass", {}).get("end_location"))
    elif type_name == "Shot":
        action_type = ActionType.SHOOT
        is_goal = shot_is_goal(event)
        success = is_goal
        raw_xg = event.get("shot", {}).get("statsbomb_xg")
        xg = float(raw_xg) if raw_xg is not None else None
        end_x, end_y = _end_location(event.get("shot", {}).get("end_location"))
    elif type_name == "Carry":
        action_type = ActionType.CARRY
        success = carry_success(event, next_event)
        end_x, end_y = _end_location(event.get("carry", {}).get("end_location"))
    elif type_name == "Dribble":
        # A dribble is modelled as a carry in the action menu, so its outcome is
        # recorded under the same type for a consistent join.
        action_type = ActionType.CARRY
        success = dribble_success(event)
        end_x, end_y = _end_location(event.get("location"))
    else:
        return None

    return ActionOutcome(
        match_id=match_id,
        event_id=event["id"],
        action_type=action_type,
        success=success,
        is_goal=is_goal,
        statsbomb_xg=xg,
        end_x=end_x,
        end_y=end_y,
    )


def iter_outcomes(events: list[dict[str, Any]], match_id: str) -> Iterator[ActionOutcome]:
    """Yield an :class:`ActionOutcome` for every on-ball action in a match."""
    for i, event in enumerate(events):
        nxt = events[i + 1] if i + 1 < len(events) else None
        outcome = outcome_for(event, match_id, nxt)
        if outcome is not None:
            yield outcome
