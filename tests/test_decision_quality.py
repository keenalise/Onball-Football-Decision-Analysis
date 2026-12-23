"""Tests for the Q and DQ arithmetic.

This module is the project's central quantity and has **no ground truth**, so
nothing downstream can catch an error here. The properties pinned down are the
ones whose failure would silently invert conclusions:

1. A failed action is worth the **negative** of the opposition's mirrored threat.
   Treating a turnover as worth zero makes every risky action look free -- the
   same class of error that inflated the xT surface in Phase 2.
2. `DQ` sums to approximately zero across a menu under a mean reference. If it
   did not, `DQ` would carry a per-decision offset and player averages would
   measure which situations a player was in.
3. `max` as a reference makes almost every played action score negative. The
   project exists partly to avoid that, so it is asserted rather than assumed.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.features import geometry as geo
from beyond_the_result.features.action_menu import ActionType
from beyond_the_result.models import decision_quality as dq
from beyond_the_result.models.success import RetainPolicy, SuccessModel, SuccessSuite
from beyond_the_result.models.xt import ExpectedThreat


def _xt(value: float = 0.05, n_x: int = 16, n_y: int = 12) -> ExpectedThreat:
    """A fitted-looking xT with a known surface."""
    model = ExpectedThreat(n_x=n_x, n_y=n_y)
    model.value = np.full((n_x, n_y), value)
    return model


def _gradient_xt(n_x: int = 16, n_y: int = 12) -> ExpectedThreat:
    """xT rising towards the attacking goal, as a real surface does."""
    model = ExpectedThreat(n_x=n_x, n_y=n_y)
    column = np.linspace(0.005, 0.30, n_x)
    model.value = np.repeat(column[:, None], n_y, axis=1)
    return model


def _suite(probability: float = 0.8) -> SuccessSuite:
    """A suite whose every head returns a fixed probability."""
    suite = SuccessSuite(retain=RetainPolicy(mode="constant", constant=probability,
                                             pressure_penalty=0.0))
    for action_type in (ActionType.PASS, ActionType.CARRY, ActionType.SHOOT):
        suite.models[action_type.value] = SuccessModel(
            action_type=action_type, estimator=None, base_rate=probability
        )
    return suite


def _menu(
    n: int = 4,
    action_types: list[str] | None = None,
    match_id: str = "m1",
    event_id: str = "e1",
) -> pd.DataFrame:
    """A candidate menu as the dataset stores it."""
    types = action_types or ["pass"] * n
    rows = []
    for i, t in enumerate(types):
        row = {
            "match_id": match_id,
            "event_id": event_id,
            "candidate_index": i,
            "observed": i == 0,
            "origin_x": 60.0,
            "origin_y": 40.0,
            "target_x": 60.0 + 5.0 * i,
            "target_y": 40.0,
            "under_pressure": False,
        }
        for other in ActionType:
            row[f"action_type_{other.value}"] = other.value == t
        rows.append(row)
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Action type decoding
# --------------------------------------------------------------------------- #


def test_action_type_is_recovered_from_the_one_hot_columns() -> None:
    frame = _menu(action_types=["pass", "shoot", "carry", "retain"])
    assert list(dq.action_type_of(frame)) == ["pass", "shoot", "carry", "retain"]


def test_every_candidate_gets_a_success_probability() -> None:
    frame = _menu(action_types=["pass", "shoot", "carry", "retain"])
    probability = dq.success_probabilities(frame, _suite(0.7))
    assert probability.shape == (4,)
    assert np.all(np.isfinite(probability))


def test_a_missing_success_model_raises_rather_than_defaulting() -> None:
    """A silent default would put a fabricated probability into every Q."""
    suite = SuccessSuite()
    suite.models.clear()
    with pytest.raises(KeyError):
        dq.success_probabilities(_menu(action_types=["pass"]), suite)


# --------------------------------------------------------------------------- #
# The failure branch
# --------------------------------------------------------------------------- #


def test_a_failed_action_is_worth_the_negated_mirrored_threat() -> None:
    """Possession loss must cost something, or risk becomes free."""
    xt = _gradient_xt()
    model = dq.TurnoverModel(mirror=True, discount=1.0)
    x = np.array([100.0])
    y = np.array([40.0])
    value = model.value(xt, x, y, np.array([False]))
    expected = -dq.xt_at(
        xt, np.array([geo.PITCH_LENGTH - 100.0]), np.array([geo.PITCH_WIDTH - 40.0])
    )
    assert value[0] == pytest.approx(expected[0])
    assert value[0] < 0.0


def test_losing_the_ball_deep_in_attack_costs_little() -> None:
    """The mirror is what makes this true: a turnover on the opponent's goal line
    leaves them with the ball in their own corner."""
    xt = _gradient_xt()
    model = dq.TurnoverModel()
    deep = model.value(xt, np.array([115.0]), np.array([40.0]), np.array([False]))[0]
    own_half = model.value(xt, np.array([20.0]), np.array([40.0]), np.array([False]))[0]
    assert abs(deep) < abs(own_half), "a turnover in our own half must cost more"


def test_disabling_the_mirror_makes_failure_free() -> None:
    """The setting exists as an ablation, and this is what it does."""
    value = dq.TurnoverModel(mirror=False).value(
        _gradient_xt(), np.array([20.0]), np.array([40.0]), np.array([False])
    )
    assert value[0] == 0.0


def test_a_missed_shot_costs_less_than_a_lost_pass_at_the_same_place() -> None:
    """A save or a miss restarts with the keeper, not with a counter-attack."""
    xt = _gradient_xt()
    model = dq.TurnoverModel(shot_recovery=0.25)
    at = (np.array([110.0]), np.array([40.0]))
    shot = model.value(xt, *at, np.array([True]))[0]
    pass_ = model.value(xt, *at, np.array([False]))[0]
    assert abs(shot) < abs(pass_)


# --------------------------------------------------------------------------- #
# Q
# --------------------------------------------------------------------------- #


def test_q_follows_the_stated_decomposition() -> None:
    """Q = p*V(success) + (1-p)*V(failure), exactly."""
    frame = _menu(n=3)
    xt = _gradient_xt()
    values = dq.action_values(frame, _suite(0.6), xt)
    expected = (
        values["p_success"] * values["v_success"]
        + (1 - values["p_success"]) * values["v_failure"]
    )
    assert np.allclose(values["q_value"], expected)


def test_a_converted_shot_is_worth_a_goal() -> None:
    frame = _menu(action_types=["shoot"])
    values = dq.action_values(frame, _suite(0.1), _gradient_xt())
    assert values["v_success"].iloc[0] == pytest.approx(dq.GOAL_VALUE)


def test_a_successful_pass_is_worth_the_threat_at_its_target() -> None:
    frame = _menu(action_types=["pass"])
    xt = _gradient_xt()
    values = dq.action_values(frame, _suite(0.9), xt)
    expected = dq.xt_at(xt, np.array([60.0]), np.array([40.0]))[0]
    assert values["v_success"].iloc[0] == pytest.approx(expected)


def test_a_certain_action_has_q_equal_to_its_success_value() -> None:
    frame = _menu(n=2)
    values = dq.action_values(frame, _suite(1.0), _gradient_xt())
    assert np.allclose(values["q_value"], values["v_success"])


def test_intermediate_columns_are_kept_for_debugging() -> None:
    """A wrong Q is almost always a wrong component; Phase 2 showed the cost of
    not being able to look."""
    values = dq.action_values(_menu(), _suite(), _gradient_xt())
    assert {"p_success", "v_success", "v_failure", "q_value"} <= set(values.columns)


# --------------------------------------------------------------------------- #
# The reference policy
# --------------------------------------------------------------------------- #


def test_the_mean_reference_is_the_weighted_average() -> None:
    q = np.array([0.1, 0.2, 0.3])
    weights = np.array([0.5, 0.25, 0.25])
    assert dq.reference_value(q, weights, "mean") == pytest.approx(0.175)


def test_an_unweighted_mean_is_used_when_no_policy_is_given() -> None:
    q = np.array([0.1, 0.2, 0.3])
    assert dq.reference_value(q, None, "mean") == pytest.approx(0.2)


def test_weights_that_sum_to_zero_fall_back_to_the_plain_mean() -> None:
    """A degenerate policy must not produce a divide-by-zero reference."""
    q = np.array([0.1, 0.3])
    assert dq.reference_value(q, np.zeros(2), "mean") == pytest.approx(0.2)


def test_max_and_p75_references_are_higher_than_the_mean() -> None:
    q = np.array([0.0, 0.1, 0.2, 0.9])
    mean = dq.reference_value(q, None, "mean")
    assert dq.reference_value(q, None, "p75") > mean
    assert dq.reference_value(q, None, "max") == pytest.approx(0.9)


def test_an_unknown_reference_mode_raises() -> None:
    with pytest.raises(dq.ReferenceModeError):
        dq.reference_value(np.array([0.1]), None, "median")
    with pytest.raises(dq.ReferenceModeError):
        dq.QConfig(reference_mode="median")


def test_an_empty_menu_references_zero_rather_than_erroring() -> None:
    assert dq.reference_value(np.array([]), None, "mean") == 0.0


# --------------------------------------------------------------------------- #
# DQ
# --------------------------------------------------------------------------- #


def test_dq_is_q_minus_the_reference() -> None:
    values = dq.action_values(_menu(n=4), _suite(0.7), _gradient_xt())
    scored = dq.decision_quality(values, selection=None, mode="mean")
    assert np.allclose(scored["dq"], scored["q_value"] - scored["reference_value"])


def test_dq_sums_to_zero_across_a_menu_under_an_unweighted_mean() -> None:
    """Otherwise `DQ` carries a per-decision offset, and a player average would
    measure which situations the player was in rather than their choices."""
    values = dq.action_values(_menu(n=5), _suite(0.7), _gradient_xt())
    scored = dq.decision_quality(values, selection=None, mode="mean")
    assert scored["dq"].sum() == pytest.approx(0.0, abs=1e-9)


def test_each_decision_is_referenced_against_its_own_menu() -> None:
    """Two decisions in one frame must not share a reference."""
    first = _menu(n=3, match_id="m1", event_id="e1")
    second = _menu(n=3, match_id="m1", event_id="e2")
    second["target_x"] = [110.0, 112.0, 114.0]
    frame = pd.concat([first, second], ignore_index=True)
    values = dq.action_values(frame, _suite(0.7), _gradient_xt())
    scored = dq.decision_quality(values, selection=None, mode="mean")
    references = scored.groupby("event_id")["reference_value"].nunique()
    assert (references == 1).all(), "a decision must have one reference"
    assert scored.groupby("event_id")["reference_value"].first().nunique() == 2


def test_a_max_reference_makes_almost_every_action_score_negative() -> None:
    """The bias the project exists to avoid (CONTEXT.md §12), demonstrated."""
    values = dq.action_values(_menu(n=8), _suite(0.7), _gradient_xt())
    scored = dq.decision_quality(values, selection=None, mode="max")
    assert (scored["dq"] <= 0).all()
    assert (scored["dq"] < 0).mean() >= 0.75


def test_the_weighted_reference_follows_the_policy() -> None:
    """Weighting towards the weakest candidate must raise everyone's DQ."""
    values = dq.action_values(_menu(n=4), _suite(0.7), _gradient_xt())
    order = np.argsort(values["q_value"].to_numpy())
    towards_worst = np.zeros(len(values))
    towards_worst[order[0]] = 1.0
    scored = dq.decision_quality(values, selection=towards_worst, mode="mean")
    flat = dq.decision_quality(values, selection=None, mode="mean")
    assert scored["dq"].mean() > flat["dq"].mean()


# --------------------------------------------------------------------------- #
# Reporting the assumptions
# --------------------------------------------------------------------------- #


def test_the_summary_records_the_assumptions_not_just_the_numbers() -> None:
    """Retain's probability is assumed and the turnover model is a choice; a
    reader must be able to see both next to the result."""
    values = dq.action_values(
        _menu(n=4, action_types=["pass", "carry", "retain", "shoot"]),
        _suite(0.7),
        _gradient_xt(),
    )
    scored = dq.decision_quality(values, selection=None, mode="mean")
    report = summary = dq.summarise(
        scored,
        mode="mean",
        retain_policy=RetainPolicy().as_dict(),
        turnover=dq.TurnoverModel().as_dict(),
    )
    d = report.as_dict()
    assert d["retain_policy"]["mode"] == "base_rate"
    assert "assumed" in d["retain_policy"]["note"]
    assert d["turnover"]["mirror"] is True
    assert summary.n_decisions == 1


def test_the_summary_breaks_down_by_action_type() -> None:
    frame = pd.concat(
        [
            _menu(n=2, action_types=["pass", "carry"], event_id="e1"),
            _menu(n=2, action_types=["shoot", "pass"], event_id="e2"),
        ],
        ignore_index=True,
    )
    values = dq.action_values(frame, _suite(0.7), _gradient_xt())
    scored = dq.decision_quality(values, selection=None, mode="mean")
    report = dq.summarise(scored, mode="mean")
    assert set(report.by_action_type) == {"pass", "shoot"}
    assert report.n_decisions == 2


def test_xt_lookup_clamps_to_the_pitch() -> None:
    xt = _xt(0.07)
    assert dq.xt_at(xt, np.array([-50.0, 500.0]), np.array([-20.0, 900.0])).tolist() == [
        pytest.approx(0.07),
        pytest.approx(0.07),
    ]


# --------------------------------------------------------------------------- #
# The exclude ablation must actually shrink the menu
# --------------------------------------------------------------------------- #


def test_excluding_retain_removes_it_from_the_menu() -> None:
    """CONTEXT.md §13.4's pass-only-vs-full-menu ablation. Accepting the flag
    while leaving retain in place with a fallback probability would be worse
    than refusing it."""
    suite = _suite(0.8)
    suite.retain = RetainPolicy(mode="exclude")
    frame = _menu(n=4, action_types=["pass", "carry", "retain", "shoot"])
    values = dq.action_values(frame, suite, _gradient_xt())
    assert "retain" not in set(values["action_type"])
    assert len(values) == 3


def test_an_excluded_option_does_not_affect_the_reference() -> None:
    """If retain were merely zero-weighted it would still shift the mean."""
    frame = _menu(n=4, action_types=["pass", "carry", "retain", "shoot"])
    included = _suite(0.8)
    excluded = _suite(0.8)
    excluded.retain = RetainPolicy(mode="exclude")

    with_retain = dq.decision_quality(
        dq.action_values(frame, included, _gradient_xt()), mode="mean"
    )
    without = dq.decision_quality(
        dq.action_values(frame, excluded, _gradient_xt()), mode="mean"
    )
    assert with_retain["reference_value"].iloc[0] != pytest.approx(
        without["reference_value"].iloc[0]
    )


def test_scoring_retain_under_an_exclude_policy_raises() -> None:
    """A silent fallback would accept the ablation flag and change nothing."""
    suite = _suite(0.8)
    suite.retain = RetainPolicy(mode="exclude")
    retain_rows = _menu(n=1, action_types=["retain"])
    with pytest.raises(KeyError, match="excluded"):
        suite.predict(retain_rows, ActionType.RETAIN)


def test_a_non_excluding_policy_leaves_the_menu_intact() -> None:
    suite = _suite(0.8)
    frame = _menu(n=4, action_types=["pass", "carry", "retain", "shoot"])
    assert len(dq.drop_excluded_candidates(frame, suite)) == 4


def test_scoring_and_the_policy_must_be_aligned_after_exclusion() -> None:
    """Regression: `action_values` filters internally, so a caller that computes
    `pi_ref` on the unfiltered frame hands `decision_quality` two arrays of
    different lengths."""
    suite = _suite(0.8)
    suite.retain = RetainPolicy(mode="exclude")
    frame = _menu(n=4, action_types=["pass", "carry", "retain", "shoot"])

    filtered = dq.drop_excluded_candidates(frame, suite)
    values = dq.action_values(frame, suite, _gradient_xt())
    assert len(values) == len(filtered)

    # The aligned call works; the unaligned one is a length mismatch.
    aligned = np.full(len(filtered), 1.0 / len(filtered))
    assert len(dq.decision_quality(values, selection=aligned, mode="mean")) == 3
    with pytest.raises(ValueError):
        dq.decision_quality(values, selection=np.full(len(frame), 0.25), mode="mean")
