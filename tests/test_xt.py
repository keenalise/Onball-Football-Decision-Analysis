"""Tests for the Expected Threat grid model.

Most tests drive the solver directly with hand-made probability grids, so the
value-iteration maths is checked against cases with a known closed-form answer
rather than against whatever the data happens to produce.
"""

from __future__ import annotations

import numpy as np
import pytest

from beyond_the_result.features import geometry as geo
from beyond_the_result.models.xt import ExpectedThreat, NotFittedError


def _manual(n_x: int = 2, n_y: int = 1) -> ExpectedThreat:
    """A model with hand-set probabilities, ready for `_solve`."""
    m = ExpectedThreat(n_x=n_x, n_y=n_y)
    m.shot_probability = np.zeros((n_x, n_y))
    m.goal_probability = np.zeros((n_x, n_y))
    m.move_probability = np.zeros((n_x, n_y))
    m.transition = np.zeros((n_x, n_y, n_x, n_y))
    return m


# --------------------------------------------------------------------------- #
# Grid
# --------------------------------------------------------------------------- #


def test_cell_covers_the_whole_pitch_and_clamps() -> None:
    m = ExpectedThreat(n_x=16, n_y=12)
    assert m.cell((0.0, 0.0)) == (0, 0)
    assert m.cell((geo.PITCH_LENGTH, geo.PITCH_WIDTH)) == (15, 11)
    assert m.cell((-10.0, -10.0)) == (0, 0)
    assert m.cell((999.0, 999.0)) == (15, 11)


def test_cells_partition_the_pitch() -> None:
    m = ExpectedThreat(n_x=4, n_y=3)
    seen = {m.cell((x + 0.5, y + 0.5)) for x in range(120) for y in range(80)}
    assert len(seen) == 12


# --------------------------------------------------------------------------- #
# Value iteration
# --------------------------------------------------------------------------- #


def test_unused_model_raises_rather_than_returning_zero() -> None:
    with pytest.raises(NotFittedError):
        ExpectedThreat().value_at((60.0, 40.0))


def test_shot_only_zone_value_equals_shot_times_goal_probability() -> None:
    m = _manual()
    m.shot_probability[0, 0] = 1.0
    m.goal_probability[0, 0] = 0.25
    m._solve()
    assert m.value[0, 0] == pytest.approx(0.25)


def test_value_propagates_backwards_through_a_move() -> None:
    """Zone 0 only moves to zone 1; zone 1 always shoots and scores 20%.

    V(1) = 0.2, so V(0) = 1.0 * 0.2 = 0.2.
    """
    m = _manual()
    m.move_probability[0, 0] = 1.0
    m.transition[0, 0, 1, 0] = 1.0
    m.shot_probability[1, 0] = 1.0
    m.goal_probability[1, 0] = 0.2
    m._solve()
    assert m.value[1, 0] == pytest.approx(0.2)
    assert m.value[0, 0] == pytest.approx(0.2)


def test_mixed_shoot_and_move_combines_both_terms() -> None:
    """V(0) = 0.5*0.1 + 0.5*V(1), with V(1) = 0.4  ->  0.05 + 0.2 = 0.25."""
    m = _manual()
    m.shot_probability[0, 0] = 0.5
    m.goal_probability[0, 0] = 0.1
    m.move_probability[0, 0] = 0.5
    m.transition[0, 0, 1, 0] = 1.0
    m.shot_probability[1, 0] = 1.0
    m.goal_probability[1, 0] = 0.4
    m._solve()
    assert m.value[0, 0] == pytest.approx(0.25)


def test_self_loop_converges_to_the_geometric_limit() -> None:
    """A zone that keeps the ball with p=0.5 and otherwise shoots at 0.1.

    V = 0.5*0.1 + 0.5*V  =>  V = 0.1
    """
    m = _manual(n_x=1, n_y=1)
    m.shot_probability[0, 0] = 0.5
    m.goal_probability[0, 0] = 0.1
    m.move_probability[0, 0] = 0.5
    m.transition[0, 0, 0, 0] = 1.0
    m._solve()
    assert m.value[0, 0] == pytest.approx(0.1, abs=1e-5)
    assert m.iterations_run < m.max_iterations, "should converge, not hit the cap"


def test_values_stay_within_probability_bounds() -> None:
    rng = np.random.default_rng(0)
    m = _manual(n_x=4, n_y=3)
    s = rng.uniform(0, 1, (4, 3))
    m.shot_probability = s
    m.move_probability = 1 - s
    m.goal_probability = rng.uniform(0, 1, (4, 3))
    t = rng.uniform(0, 1, (4, 3, 4, 3))
    m.transition = t / t.sum(axis=(2, 3), keepdims=True)
    m._solve()
    assert np.all(m.value >= 0.0)
    assert np.all(m.value <= 1.0)


def test_zero_everywhere_gives_zero_value() -> None:
    m = _manual(n_x=3, n_y=2)
    m._solve()
    assert np.allclose(m.value, 0.0)


# --------------------------------------------------------------------------- #
# Fitting from events
# --------------------------------------------------------------------------- #


def _event(type_name: str, loc: list[float], **kw) -> dict:
    return {"id": "e", "type": {"name": type_name}, "location": loc, **kw}


def test_incomplete_passes_are_excluded_from_transitions() -> None:
    """A failed pass ends the possession; crediting it with reaching the target
    would make every risky pass look free."""
    m = ExpectedThreat()
    completed = _event("Pass", [10.0, 40.0], **{"pass": {"end_location": [100.0, 40.0]}})
    failed = _event(
        "Pass",
        [10.0, 40.0],
        **{"pass": {"end_location": [100.0, 40.0], "outcome": {"name": "Incomplete"}}},
    )
    assert m._move_destination(completed, "Pass") == (100.0, 40.0)
    assert m._move_destination(failed, "Pass") is None


def test_incomplete_dribbles_are_excluded() -> None:
    m = ExpectedThreat()
    good = _event("Dribble", [50.0, 40.0], dribble={"outcome": {"name": "Complete"}})
    bad = _event("Dribble", [50.0, 40.0], dribble={"outcome": {"name": "Incomplete"}})
    assert m._move_destination(good, "Dribble") == (50.0, 40.0)
    assert m._move_destination(bad, "Dribble") is None


def test_move_without_an_end_location_is_skipped() -> None:
    m = ExpectedThreat()
    assert m._move_destination(_event("Carry", [50.0, 40.0], carry={}), "Carry") is None


def test_summary_reports_convergence() -> None:
    m = _manual(n_x=1, n_y=1)
    m.shot_probability[0, 0] = 1.0
    m.goal_probability[0, 0] = 0.3
    m._solve()
    s = m.summary()
    assert s["converged"] is True
    assert s["value_max"] == pytest.approx(0.3)


def test_non_convergence_raises_rather_than_returning_a_half_solved_surface() -> None:
    """A silently half-solved value function would be wrong everywhere downstream."""
    from beyond_the_result.models.xt import ConvergenceError

    m = _manual(n_x=1, n_y=1)
    # A zone that only ever moves to itself can never terminate, so the value
    # never settles.
    m.move_probability[0, 0] = 1.0
    m.transition[0, 0, 0, 0] = 1.0
    m.shot_probability[0, 0] = 0.0
    m.goal_probability[0, 0] = 0.0
    m.max_iterations = 5
    m.tolerance = 0.0  # unreachable, forces the cap
    with pytest.raises(ConvergenceError):
        m._solve()


def test_failed_moves_count_as_attempts_but_contribute_no_transition() -> None:
    """Possession loss must be visible to the model.

    If a failed move were dropped entirely and the rows renormalised, the ball
    would random-walk until a shot and every zone's value would inflate. An
    earlier version of this model had exactly that bug: it put the minimum zone
    value at 0.097, i.e. it claimed a team's own goal line was worth ~10% of a
    goal.
    """
    m = ExpectedThreat(n_x=2, n_y=1)
    completed = {
        "id": "a",
        "type": {"name": "Pass"},
        "location": [10.0, 40.0],
        "pass": {"end_location": [100.0, 40.0]},
    }
    failed = {
        "id": "b",
        "type": {"name": "Pass"},
        "location": [10.0, 40.0],
        "pass": {"end_location": [100.0, 40.0], "outcome": {"name": "Incomplete"}},
    }
    m.fit_from_events([completed, failed, failed, failed])

    # One of four attempts arrived, so the row must sum to 0.25, not 1.0.
    assert m.transition[0, 0].sum() == pytest.approx(0.25)


def test_transition_rows_never_exceed_one() -> None:
    m = ExpectedThreat(n_x=2, n_y=1)
    events = [
        {
            "id": str(i),
            "type": {"name": "Pass"},
            "location": [10.0, 40.0],
            "pass": {"end_location": [100.0, 40.0]},
        }
        for i in range(5)
    ]
    m.fit_from_events(events)
    assert m.transition.sum(axis=(2, 3)).max() <= 1.0 + 1e-9
