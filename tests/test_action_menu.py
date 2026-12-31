"""Tests for feasible action-set construction.

The leakage tests in this module matter most. If the played action is
distinguishable from the alternatives by anything other than its ``observed``
label, the whole counterfactual exercise is circular and every result is void.
"""

from __future__ import annotations

import pytest

from beyond_the_result.features import action_menu as am
from beyond_the_result.features import geometry as geo
from beyond_the_result.features.action_menu import (
    ActionType,
    Candidate,
    DecisionState,
    MenuConfig,
    MenuStats,
    PlayerSnapshot,
    build_menu,
    state_from_event,
)


def _state(
    origin: tuple[float, float] = (60.0, 40.0),
    n_teammates: int = 5,
    n_opponents: int = 6,
    observed_type: ActionType | None = None,
    observed_target: tuple[float, float] | None = None,
    visible_area: tuple = (),
) -> DecisionState:
    players = [PlayerSnapshot(origin, teammate=True, actor=True, keeper=False)]
    for i in range(n_teammates):
        players.append(
            PlayerSnapshot((70.0 + i * 3, 20.0 + i * 8), teammate=True, actor=False, keeper=False)
        )
    for i in range(n_opponents):
        players.append(
            PlayerSnapshot((85.0 + i * 2, 25.0 + i * 7), teammate=False, actor=False, keeper=False)
        )
    return DecisionState(
        match_id="m1",
        event_id="e1",
        origin=origin,
        players=tuple(players),
        visible_area=visible_area,
        observed_type=observed_type,
        observed_target=observed_target,
    )


# --------------------------------------------------------------------------- #
# Structure
# --------------------------------------------------------------------------- #


def test_menu_contains_every_action_type_near_goal() -> None:
    menu = build_menu(_state(origin=(100.0, 40.0)))
    types = {c.action_type for c in menu}
    assert types == {ActionType.PASS, ActionType.SHOOT, ActionType.CARRY, ActionType.RETAIN}


def test_every_visible_teammate_becomes_a_pass_candidate() -> None:
    state = _state(n_teammates=7)
    menu = build_menu(state)
    teammate_passes = [c for c in menu if c.teammate_index is not None]
    assert len(teammate_passes) == 7
    assert {c.target for c in teammate_passes} == {t.location for t in state.teammates}


def test_actor_is_never_a_pass_target() -> None:
    """A player cannot pass to themselves."""
    state = _state()
    menu = build_menu(state)
    assert all(c.target != state.origin or c.action_type is ActionType.RETAIN for c in menu)


def test_retain_is_always_available() -> None:
    menu = build_menu(_state(origin=(10.0, 40.0)))
    assert any(c.action_type is ActionType.RETAIN for c in menu)


def test_shot_is_excluded_from_implausible_distance() -> None:
    """A shot from the own half is not a realistic alternative."""
    far = build_menu(_state(origin=(20.0, 40.0)))
    assert not any(c.action_type is ActionType.SHOOT for c in far)
    near = build_menu(_state(origin=(100.0, 40.0)))
    assert any(c.action_type is ActionType.SHOOT for c in near)


def test_candidate_cap_bounds_the_open_space_grid() -> None:
    """The cap trims the expandable grid, not the structural options."""
    cfg = MenuConfig(max_candidates=12, space_grid_step=5.0)
    menu = build_menu(_state(n_teammates=10), cfg)
    space = [c for c in menu if c.action_type is ActionType.PASS and c.teammate_index is None]
    structural = [c for c in menu if c not in space]
    assert len(structural) + len(space) == len(menu)
    assert len(space) <= max(0, 12 - len(structural))


def test_structural_candidates_are_never_dropped_by_the_cap() -> None:
    """A real teammate is a real option; trimming one would bias the policy."""
    cfg = MenuConfig(max_candidates=1, space_grid_step=5.0)
    menu = build_menu(_state(origin=(100.0, 40.0), n_teammates=9), cfg)
    assert sum(1 for c in menu if c.teammate_index is not None) == 9
    assert any(c.action_type is ActionType.SHOOT for c in menu)
    assert not [c for c in menu if c.action_type is ActionType.PASS and c.teammate_index is None]


def test_cap_preserves_structural_candidates() -> None:
    """Trimming must drop open-space grid points, never teammates or the shot."""
    cfg = MenuConfig(max_candidates=14, space_grid_step=5.0)
    state = _state(origin=(100.0, 40.0), n_teammates=6)
    menu = build_menu(state, cfg)
    assert sum(1 for c in menu if c.teammate_index is not None) == 6
    assert any(c.action_type is ActionType.SHOOT for c in menu)
    assert any(c.action_type is ActionType.RETAIN for c in menu)


def test_menu_works_without_a_freeze_frame() -> None:
    """13.4% of on-ball actions have no frame; the menu must degrade, not crash."""
    state = DecisionState(match_id="m", event_id="e", origin=(60.0, 40.0), players=())
    menu = build_menu(state)
    assert menu
    assert not state.has_frame
    assert not any(c.teammate_index is not None for c in menu)


# --------------------------------------------------------------------------- #
# Leakage guards
# --------------------------------------------------------------------------- #


def test_exactly_one_candidate_is_marked_observed() -> None:
    state = _state(observed_type=ActionType.PASS, observed_target=(70.0, 20.0))
    menu = build_menu(state)
    assert sum(1 for c in menu if c.observed) == 1


def test_observed_candidate_is_structurally_identical_to_the_others() -> None:
    """The core leakage guard.

    Apart from the `observed` label, the played action must carry no field that
    distinguishes it. If it did, any model could identify it for free.
    """
    state = _state(observed_type=ActionType.PASS, observed_target=(70.0, 20.0))
    menu = build_menu(state)
    chosen = next(c for c in menu if c.observed)

    def subcategory(c: Candidate) -> tuple:
        # teammate passes and open-space passes legitimately differ in
        # teammate_index, so compare like with like
        return (c.action_type, c.teammate_index is None)

    peers = [c for c in menu if not c.observed and subcategory(c) == subcategory(chosen)]
    assert peers, "expected comparable alternatives in the same subcategory"

    def fingerprint(c: Candidate) -> tuple:
        return (type(c.action_type), type(c.target), type(c.teammate_index), type(c.target_visible))

    assert all(fingerprint(p) == fingerprint(chosen) for p in peers)


def test_no_candidate_exposes_the_outcome() -> None:
    """Candidates must carry no post-action information at all."""
    menu = build_menu(_state(observed_type=ActionType.PASS, observed_target=(70.0, 20.0)))
    allowed = {"action_type", "target", "observed", "teammate_index", "target_visible"}
    for c in menu:
        assert set(vars(c)) <= allowed, set(vars(c)) - allowed


def test_state_carries_no_player_identity() -> None:
    """Identity features would make the model circular (AGENTS.md §2.4)."""
    state = _state()
    for p in state.players:
        assert set(vars(p)) == {"location", "teammate", "actor", "keeper"}


def test_menu_is_identical_whether_or_not_the_observed_action_is_known() -> None:
    """Knowing what happened must not change which candidates exist."""
    without = build_menu(_state())
    with_obs = build_menu(_state(observed_type=ActionType.PASS, observed_target=(70.0, 20.0)))
    assert [(c.action_type, c.target) for c in without] == [
        (c.action_type, c.target) for c in with_obs
    ]


# --------------------------------------------------------------------------- #
# Visibility handling
# --------------------------------------------------------------------------- #


def test_targets_outside_the_visible_area_are_flagged() -> None:
    small_area = ((50.0, 30.0), (70.0, 30.0), (70.0, 50.0), (50.0, 50.0))
    menu = build_menu(_state(visible_area=small_area), MenuConfig(space_grid_step=10.0))
    space = [c for c in menu if c.action_type is ActionType.PASS and c.teammate_index is None]
    assert space, "expected some open-space candidates"
    assert any(not c.target_visible for c in space), "some space must fall outside the polygon"


def test_everything_is_visible_when_no_polygon_is_available() -> None:
    """The permissive default, recorded explicitly in the module docstring."""
    menu = build_menu(_state(visible_area=()))
    assert all(c.target_visible for c in menu)


# --------------------------------------------------------------------------- #
# Event adaptation
# --------------------------------------------------------------------------- #


def test_state_from_event_reads_only_pre_action_fields() -> None:
    event = {
        "id": "abc",
        "type": {"name": "Pass"},
        "location": [60.0, 40.0],
        "play_pattern": {"name": "Regular Play"},
        "under_pressure": True,
        "period": 2,
        "minute": 63,
        "position": {"name": "Left Back"},
        "pass": {
            "end_location": [80.0, 30.0],
            "outcome": {"name": "Incomplete"},  # must be ignored
            "recipient": {"id": 999},  # must be ignored
        },
    }
    frame = {
        "visible_area": [0.0, 0.0, 120.0, 0.0, 120.0, 80.0, 0.0, 80.0],
        "freeze_frame": [
            {"location": [60.0, 40.0], "teammate": True, "actor": True, "keeper": False},
            {"location": [80.0, 30.0], "teammate": True, "actor": False, "keeper": False},
            {"location": [90.0, 35.0], "teammate": False, "actor": False, "keeper": False},
        ],
    }
    state = state_from_event(event, frame, "m1")
    assert state.origin == (60.0, 40.0)
    assert state.observed_type is ActionType.PASS
    assert state.observed_target == (80.0, 30.0)
    assert state.under_pressure and state.period == 2 and state.minute == 63
    assert state.n_visible_teammates == 1 and state.n_visible_opponents == 1
    # the outcome and recipient must not have survived into the state
    assert "Incomplete" not in repr(state)
    assert "999" not in repr(state)


def test_state_from_event_handles_a_missing_frame() -> None:
    event = {"id": "x", "type": {"name": "Carry"}, "location": [50.0, 40.0], "carry": {}}
    state = state_from_event(event, None, "m1")
    assert not state.has_frame
    assert state.observed_type is ActionType.CARRY


def test_shot_target_is_the_goal() -> None:
    event = {"id": "s", "type": {"name": "Shot"}, "location": [100.0, 40.0], "shot": {}}
    state = state_from_event(event, None, "m1")
    assert state.observed_type is ActionType.SHOOT
    assert state.observed_target == geo.GOAL_CENTRE


# --------------------------------------------------------------------------- #
# Stats
# --------------------------------------------------------------------------- #


def test_menu_stats_accumulate() -> None:
    stats = MenuStats()
    for _ in range(3):
        stats.update(
            build_menu(_state(observed_type=ActionType.PASS, observed_target=(70.0, 20.0)))
        )
    assert stats.n_decisions == 3
    assert stats.mean_candidates > 0
    assert stats.observed_match_rate == pytest.approx(1.0)


# --- dead balls ------------------------------------------------------------ #


def _restart_event(kind: str, action: str = "Pass") -> dict:
    return {
        "id": "r", "type": {"name": action}, "location": [100.0, 40.0],
        action.lower(): {"type": {"name": kind}, "end_location": [110.0, 45.0]},
    }


@pytest.mark.parametrize(
    ("event", "allowed"),
    [
        (_restart_event("Kick Off"), {"pass", "shoot"}),
        (_restart_event("Throw-in"), {"pass"}),
        (_restart_event("Corner"), {"pass", "shoot"}),
        (_restart_event("Penalty", "Shot"), {"pass", "shoot"}),
        (_restart_event("Recovery"), {"pass", "shoot", "carry", "retain"}),
        (_restart_event("Open Play", "Shot"), {"pass", "shoot", "carry", "retain"}),
    ],
)
def test_impossible_options_leave_the_menu_at_a_dead_ball(event: dict, allowed: set[str]) -> None:
    state = am.state_from_event(event, None, "m")
    menu = am.build_menu(state)
    assert {c.action_type.value for c in menu} == allowed
    assert sum(c.observed for c in menu) == 1  # what was played is never removed
    old = am.build_menu(state, am.MenuConfig(respect_restarts=False))
    assert {c.action_type.value for c in old} == {"pass", "shoot", "carry", "retain"}


def test_the_menu_does_not_reveal_what_was_played() -> None:
    """A free kick that is shot and one that is passed offer the same options."""
    menus = [
        [(c.action_type, c.target) for c in am.build_menu(am.state_from_event(e, None, "m"))]
        for e in (_restart_event("Free Kick"), _restart_event("Free Kick", "Shot"))
    ]
    assert menus[0] == menus[1]
