"""Tests for (state, candidate) feature extraction.

The schema tests are leakage guards: they make the feature/label boundary
machine-checkable so a future edit cannot quietly promote an outcome field into
the model's inputs.
"""

from __future__ import annotations

import math

import pytest

from beyond_the_result.features import geometry as geo
from beyond_the_result.features.action_menu import (
    ActionType,
    Candidate,
    DecisionState,
    PlayerSnapshot,
    build_menu,
)
from beyond_the_result.features.extraction import (
    ALL_COLUMNS,
    FEATURE_COLUMNS,
    KEY_COLUMNS,
    LABEL_COLUMNS,
    PLAY_PATTERNS,
    UNKNOWN_DISTANCE,
    encode_play_pattern,
    extract,
    extract_menu,
)


def _state(
    origin: tuple[float, float] = (60.0, 40.0),
    opponents: list[tuple[float, float]] | None = None,
    with_frame: bool = True,
) -> DecisionState:
    players: list[PlayerSnapshot] = []
    if with_frame:
        players.append(PlayerSnapshot(origin, teammate=True, actor=True, keeper=False))
        players.append(PlayerSnapshot((80.0, 30.0), teammate=True, actor=False, keeper=False))
        for o in opponents if opponents is not None else [(70.0, 40.0), (90.0, 45.0)]:
            players.append(PlayerSnapshot(o, teammate=False, actor=False, keeper=False))
    return DecisionState(
        match_id="m1",
        event_id="e1",
        origin=origin,
        players=tuple(players),
        play_pattern="From Corner",
        under_pressure=True,
        period=2,
        minute=70,
    )


def _candidate(target: tuple[float, float] = (80.0, 30.0), **kw) -> Candidate:
    return Candidate(action_type=kw.pop("action_type", ActionType.PASS), target=target, **kw)


# --------------------------------------------------------------------------- #
# Schema — the leakage guards
# --------------------------------------------------------------------------- #


def test_record_contains_exactly_the_declared_columns() -> None:
    record = extract(_state(), _candidate(), 0)
    assert set(record) == set(ALL_COLUMNS)


def test_keys_features_and_labels_are_disjoint() -> None:
    assert not set(KEY_COLUMNS) & set(FEATURE_COLUMNS)
    assert not set(FEATURE_COLUMNS) & set(LABEL_COLUMNS)
    assert not set(KEY_COLUMNS) & set(LABEL_COLUMNS)


def test_observed_is_a_label_not_a_feature() -> None:
    """If `observed` ever became a feature the task would be trivially solved."""
    assert "observed" in LABEL_COLUMNS
    assert "observed" not in FEATURE_COLUMNS


def test_no_feature_name_hints_at_an_outcome() -> None:
    """Cheap tripwire against a future edit introducing post-action information.

    No pattern containing "goal" is forbidden: the goalmouth is a fixed part of
    the pitch, so `distance_to_goal`, `angle_to_goal` and
    `opponents_closer_to_goal_than_target` are all geometry knowable before the
    action. The forbidden terms name what *happened*, not where the goal is.
    """
    forbidden = (
        "outcome",
        "recipient",
        "success",
        "completed",
        "result",
        "xg",
        "scored",
        "conceded",
        "is_goal",
        "was_goal",
    )
    for column in FEATURE_COLUMNS:
        assert not any(f in column.lower() for f in forbidden), column


def test_no_feature_carries_player_identity() -> None:
    forbidden = ("player", "name", "id")
    for column in FEATURE_COLUMNS:
        assert not any(f in column.lower() for f in forbidden), column


def test_features_are_all_numeric_or_boolean() -> None:
    """Parquet and every model downstream expect primitives, not objects."""
    record = extract(_state(), _candidate(), 0)
    for column in FEATURE_COLUMNS:
        assert isinstance(record[column], int | float | bool), (column, type(record[column]))


# --------------------------------------------------------------------------- #
# Values
# --------------------------------------------------------------------------- #


def test_action_type_is_one_hot() -> None:
    for action_type in ActionType:
        record = extract(_state(), _candidate(action_type=action_type), 0)
        flags = [
            record["action_type_pass"],
            record["action_type_shoot"],
            record["action_type_carry"],
            record["action_type_retain"],
        ]
        assert sum(flags) == 1, (action_type, flags)


def test_geometry_features_match_the_primitives() -> None:
    state = _state(origin=(60.0, 40.0))
    cand = _candidate(target=(80.0, 30.0))
    record = extract(state, cand, 0)
    assert record["origin_distance_to_goal"] == pytest.approx(geo.distance_to_goal((60.0, 40.0)))
    assert record["target_distance_to_goal"] == pytest.approx(geo.distance_to_goal((80.0, 30.0)))
    assert record["action_length"] == pytest.approx(geo.distance((60.0, 40.0), (80.0, 30.0)))
    assert record["progression"] == pytest.approx(geo.progression((60.0, 40.0), (80.0, 30.0)))
    assert record["is_forward"] is True


def test_bearing_is_zero_straight_at_goal_and_pi_directly_backwards() -> None:
    state = _state(origin=(60.0, 40.0))
    forward = extract(state, _candidate(target=(100.0, 40.0)), 0)
    backward = extract(state, _candidate(target=(20.0, 40.0)), 0)
    assert forward["action_bearing_rel_goal"] == pytest.approx(0.0, abs=1e-9)
    assert backward["action_bearing_rel_goal"] == pytest.approx(math.pi, abs=1e-9)


def test_opponents_in_lane_is_counted() -> None:
    state = _state(origin=(60.0, 40.0), opponents=[(70.0, 40.0), (70.0, 70.0)])
    record = extract(state, _candidate(target=(80.0, 40.0)), 0)
    assert record["opponents_in_lane"] == 1


def test_unknown_distance_sentinel_when_no_opponents_are_visible() -> None:
    """None must not be silently coerced to a large distance."""
    state = _state(opponents=[])
    record = extract(state, _candidate(), 0)
    assert record["nearest_opponent_at_origin"] == UNKNOWN_DISTANCE
    assert record["nearest_opponent_at_target"] == UNKNOWN_DISTANCE
    assert UNKNOWN_DISTANCE < 0, "the sentinel must be unreachable as a real distance"


def test_visibility_covariates_are_recorded() -> None:
    state = _state(opponents=[(70.0, 40.0), (90.0, 45.0), (95.0, 20.0)])
    record = extract(state, _candidate(), 0)
    assert record["has_frame"] is True
    assert record["n_visible_opponents"] == 3
    assert record["n_visible_teammates"] == 1


def test_frameless_state_is_flagged_rather_than_dropped() -> None:
    """13.4% of on-ball actions have no frame; they must stay usable."""
    record = extract(_state(with_frame=False), _candidate(), 0)
    assert record["has_frame"] is False
    assert record["n_visible_opponents"] == 0
    assert record["nearest_opponent_at_origin"] == UNKNOWN_DISTANCE


def test_match_context_is_carried_through() -> None:
    record = extract(_state(), _candidate(), 0)
    assert record["under_pressure"] is True
    assert record["period"] == 2
    assert record["minute"] == 70
    assert record["play_pattern_code"] == PLAY_PATTERNS.index("From Corner")


def test_unknown_play_pattern_maps_to_minus_one_not_zero() -> None:
    """Colliding with index 0 would silently relabel it as Regular Play."""
    assert encode_play_pattern("Something Novel") == -1
    assert encode_play_pattern("Regular Play") == 0


# --------------------------------------------------------------------------- #
# Menu-level extraction
# --------------------------------------------------------------------------- #


def test_extract_menu_emits_one_record_per_candidate() -> None:
    state = _state()
    menu = build_menu(state)
    records = extract_menu(state, menu)
    assert len(records) == len(menu)
    assert [r["candidate_index"] for r in records] == list(range(len(menu)))


def test_candidate_index_is_unique_within_a_decision() -> None:
    state = _state()
    records = extract_menu(state, build_menu(state))
    indices = [r["candidate_index"] for r in records]
    assert len(set(indices)) == len(indices)


def test_exactly_one_observed_label_per_decision_when_an_action_was_played() -> None:
    state = DecisionState(
        match_id="m",
        event_id="e",
        origin=(60.0, 40.0),
        players=(PlayerSnapshot((80.0, 30.0), teammate=True, actor=False, keeper=False),),
        observed_type=ActionType.PASS,
        observed_target=(80.0, 30.0),
    )
    records = extract_menu(state, build_menu(state))
    assert sum(1 for r in records if r["observed"]) == 1
