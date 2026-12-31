"""Tests for outcome-label extraction.

The pass-success tests matter most. StatsBomb omits `pass.outcome` on completed
passes, so a naive reading inverts the label on 82% of passes -- which would look
like a working model trained on noise.
"""

from __future__ import annotations

import pytest

from beyond_the_result.data import labels
from beyond_the_result.features.action_menu import ActionType


def _pass(outcome: str | None = None, end: list[float] | None = None) -> dict:
    p: dict = {"end_location": end or [80.0, 30.0]}
    if outcome is not None:
        p["outcome"] = {"name": outcome}
    return {"id": "p1", "type": {"name": "Pass"}, "pass": p}


def _shot(outcome: str, xg: float | None = 0.12) -> dict:
    s: dict = {"outcome": {"name": outcome}, "end_location": [120.0, 40.0]}
    if xg is not None:
        s["statsbomb_xg"] = xg
    return {"id": "s1", "type": {"name": "Shot"}, "shot": s}


# --------------------------------------------------------------------------- #
# Pass
# --------------------------------------------------------------------------- #


def test_missing_outcome_means_the_pass_was_completed() -> None:
    """The schema trap: absence of `outcome` is success, not missing data."""
    assert labels.pass_success(_pass(outcome=None)) is True


@pytest.mark.parametrize(
    "outcome", ["Incomplete", "Out", "Pass Offside", "Injury Clearance", "Unknown"]
)
def test_failure_outcomes_are_recognised(outcome: str) -> None:
    assert labels.pass_success(_pass(outcome)) is False


def test_an_unrecognised_outcome_is_treated_as_success() -> None:
    """Only the enumerated failure modes count as failure."""
    assert labels.pass_success(_pass("Some New Outcome")) is True


def test_pass_outcome_record_is_complete() -> None:
    o = labels.outcome_for(_pass(end=[90.0, 20.0]), "m1")
    assert o is not None
    assert o.action_type is ActionType.PASS
    assert o.success is True
    assert (o.end_x, o.end_y) == (90.0, 20.0)
    assert o.is_goal is None and o.statsbomb_xg is None


# --------------------------------------------------------------------------- #
# Shot
# --------------------------------------------------------------------------- #


def test_only_a_goal_counts_as_a_successful_shot() -> None:
    assert labels.shot_is_goal(_shot("Goal")) is True
    for miss in ("Saved", "Off T", "Blocked", "Wayward", "Post"):
        assert labels.shot_is_goal(_shot(miss)) is False


def test_shot_success_equals_is_goal() -> None:
    o = labels.outcome_for(_shot("Goal"), "m1")
    assert o is not None and o.success is True and o.is_goal is True


def test_statsbomb_xg_is_captured_as_a_reference_value() -> None:
    o = labels.outcome_for(_shot("Saved", xg=0.37), "m1")
    assert o is not None and o.statsbomb_xg == pytest.approx(0.37)


def test_missing_statsbomb_xg_is_none_not_zero() -> None:
    """Zero would be a fabricated probability."""
    o = labels.outcome_for(_shot("Saved", xg=None), "m1")
    assert o is not None and o.statsbomb_xg is None


# --------------------------------------------------------------------------- #
# Dribble
# --------------------------------------------------------------------------- #


def test_dribble_success_requires_an_explicit_complete_outcome() -> None:
    complete = {
        "id": "d",
        "type": {"name": "Dribble"},
        "location": [50.0, 40.0],
        "dribble": {"outcome": {"name": "Complete"}},
    }
    incomplete = {
        "id": "d",
        "type": {"name": "Dribble"},
        "location": [50.0, 40.0],
        "dribble": {"outcome": {"name": "Incomplete"}},
    }
    assert labels.dribble_success(complete) is True
    assert labels.dribble_success(incomplete) is False


def test_dribble_is_recorded_under_the_carry_action_type() -> None:
    """The action menu models a dribble as a carry, so the join must agree."""
    o = labels.outcome_for(
        {
            "id": "d",
            "type": {"name": "Dribble"},
            "location": [50.0, 40.0],
            "dribble": {"outcome": {"name": "Complete"}},
        },
        "m1",
    )
    assert o is not None and o.action_type is ActionType.CARRY


# --------------------------------------------------------------------------- #
# Carry
# --------------------------------------------------------------------------- #


def test_carry_success_is_possession_retention() -> None:
    carry = {
        "id": "c",
        "type": {"name": "Carry"},
        "possession_team": {"id": 1},
        "carry": {"end_location": [70.0, 40.0]},
    }
    kept = {"possession_team": {"id": 1}}
    lost = {"possession_team": {"id": 2}}
    assert labels.carry_success(carry, kept) is True
    assert labels.carry_success(carry, lost) is False


def test_carry_success_is_none_at_the_end_of_a_match() -> None:
    """No next event means no evidence; inventing a value would be a guess."""
    carry = {"id": "c", "type": {"name": "Carry"}, "possession_team": {"id": 1}, "carry": {}}
    assert labels.carry_success(carry, None) is None


# --------------------------------------------------------------------------- #
# Iteration
# --------------------------------------------------------------------------- #


def test_non_on_ball_events_are_skipped() -> None:
    assert labels.outcome_for({"id": "x", "type": {"name": "Pressure"}}, "m1") is None


def test_iter_outcomes_covers_only_on_ball_actions() -> None:
    events = [
        _pass(),
        {"id": "pr", "type": {"name": "Pressure"}},
        _shot("Goal"),
        {"id": "br", "type": {"name": "Ball Receipt*"}},
    ]
    out = list(labels.iter_outcomes(events, "m1"))
    assert [o.action_type for o in out] == [ActionType.PASS, ActionType.SHOOT]


def test_iter_outcomes_passes_the_next_event_for_carry_retention() -> None:
    events = [
        {
            "id": "c",
            "type": {"name": "Carry"},
            "possession_team": {"id": 7},
            "carry": {"end_location": [70.0, 40.0]},
        },
        {"id": "p", "type": {"name": "Pass"}, "possession_team": {"id": 7}, "pass": {}},
    ]
    out = list(labels.iter_outcomes(events, "m1"))
    assert out[0].success is True


def test_every_outcome_is_serialisable() -> None:
    for ev in (_pass(), _shot("Goal")):
        o = labels.outcome_for(ev, "m1")
        assert o is not None
        d = o.as_dict()
        assert set(d) == {
            "match_id",
            "event_id",
            "action_type",
            "success",
            "is_goal",
            "statsbomb_xg",
            "end_x",
            "end_y",
        }
