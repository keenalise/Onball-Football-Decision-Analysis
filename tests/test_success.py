"""Tests for the per-action-type success models.

The load-bearing concern is ``retain``: the menu generates it for every decision
and **no StatsBomb event ever labels it**, so its probability is an assumption.
If that assumption were to leak in silently -- as a pass model's output, or as a
quietly-chosen constant -- every `Q` would contain a fabricated number with
nothing marking it as such.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.features.action_menu import ActionType
from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models import success as suc


def _rows(n: int = 10, pressure: bool = False, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    frame = pd.DataFrame(
        rng.normal(0, 1, (n, len(FEATURE_COLUMNS))), columns=list(FEATURE_COLUMNS)
    )
    frame["under_pressure"] = float(pressure)
    return frame


def _labelled(n: int = 2000, base_rate: float = 0.85, seed: int = 0) -> pd.DataFrame:
    """Rows whose label depends on one feature, so a model can learn something."""
    rng = np.random.default_rng(seed)
    frame = _rows(n, seed=seed)
    signal = frame[FEATURE_COLUMNS[5]].to_numpy()
    probability = np.clip(base_rate + 0.2 * signal, 0.02, 0.98)
    frame["success"] = (rng.random(n) < probability).astype(int)
    return frame


# --------------------------------------------------------------------------- #
# Retain -- the unlearnable option
# --------------------------------------------------------------------------- #


def test_retain_is_not_in_the_learnable_types() -> None:
    """No played action means "keep the ball where it is"."""
    assert ActionType.RETAIN not in suc.LEARNABLE_TYPES
    assert set(suc.LEARNABLE_TYPES) == {
        ActionType.PASS,
        ActionType.CARRY,
        ActionType.SHOOT,
    }


def test_the_retain_policy_declares_itself_as_an_assumption() -> None:
    """A reader must be able to see this number was chosen, not measured."""
    described = suc.RetainPolicy().as_dict()
    assert "assumed" in described["note"]
    assert described["mode"] == "base_rate"


def test_retain_uses_the_measured_retention_rate_by_default() -> None:
    policy = suc.RetainPolicy(mode="base_rate", pressure_penalty=0.0)
    out = policy.probability(0.77, np.zeros(3))
    assert np.allclose(out, 0.77)


def test_retain_under_pressure_is_harder() -> None:
    policy = suc.RetainPolicy(mode="base_rate", pressure_penalty=0.1)
    out = policy.probability(0.8, np.array([0.0, 1.0]))
    assert out[0] == pytest.approx(0.8)
    assert out[1] == pytest.approx(0.7)


def test_retain_probability_stays_in_range() -> None:
    policy = suc.RetainPolicy(mode="constant", constant=0.05, pressure_penalty=0.9)
    assert np.all(policy.probability(0.05, np.ones(4)) >= 0.0)


def test_an_unknown_retain_mode_raises() -> None:
    with pytest.raises(ValueError, match="unknown retain mode"):
        suc.RetainPolicy(mode="guess")


def test_exclude_mode_is_reported_as_excluded() -> None:
    """CONTEXT.md §13.4 lists pass-only vs full menu as an ablation axis."""
    assert suc.RetainPolicy(mode="exclude").excluded
    assert not suc.RetainPolicy(mode="base_rate").excluded


def test_the_retention_rate_is_measured_from_carry_outcomes() -> None:
    frame = pd.DataFrame({"success": [1, 1, 1, 0]})
    assert suc.measure_retention_base_rate(frame) == pytest.approx(0.75)


def test_measuring_retention_on_no_data_raises() -> None:
    with pytest.raises(suc.InsufficientDataError):
        suc.measure_retention_base_rate(pd.DataFrame({"success": []}))


# --------------------------------------------------------------------------- #
# Fitting
# --------------------------------------------------------------------------- #


def test_a_model_learns_a_learnable_signal() -> None:
    train = _labelled(seed=1)
    evaluation = {"validation": _labelled(seed=2)}
    model = suc.train_success_model(ActionType.PASS, train, evaluation)
    assert not model.is_base_rate_only
    report = model.reports["validation"]
    assert report.brier < report.brier_baseline


def test_too_little_data_falls_back_to_the_base_rate_and_says_so() -> None:
    """A silent substitution would put a constant into Q with no trace."""
    train = _labelled(n=100, seed=3)
    model = suc.train_success_model(
        ActionType.SHOOT, train, {"validation": _labelled(n=100, seed=4)}
    )
    assert model.is_base_rate_only
    assert model.as_dict()["base_rate_only"] is True


def test_a_single_class_falls_back_rather_than_erroring() -> None:
    train = _labelled(n=1000, seed=5)
    train["success"] = 1
    model = suc.train_success_model(ActionType.PASS, train, {})
    assert model.is_base_rate_only
    assert model.base_rate == pytest.approx(1.0)


def test_no_training_rows_raises() -> None:
    with pytest.raises(suc.InsufficientDataError):
        suc.train_success_model(ActionType.PASS, pd.DataFrame(), {})


def test_a_base_rate_model_predicts_a_constant() -> None:
    model = suc.SuccessModel(action_type=ActionType.PASS, estimator=None, base_rate=0.6)
    out = model.predict(_rows(5))
    assert np.allclose(out, 0.6)


def test_predicting_on_an_empty_frame_returns_an_empty_array() -> None:
    model = suc.SuccessModel(action_type=ActionType.PASS, base_rate=0.6)
    assert model.predict(pd.DataFrame()).shape == (0,)


# --------------------------------------------------------------------------- #
# The suite
# --------------------------------------------------------------------------- #


def _suite() -> suc.SuccessSuite:
    suite = suc.SuccessSuite(
        retain=suc.RetainPolicy(mode="base_rate", pressure_penalty=0.1),
        retention_base_rate=0.8,
    )
    for action_type in suc.LEARNABLE_TYPES:
        suite.models[action_type.value] = suc.SuccessModel(
            action_type=action_type, base_rate=0.5
        )
    return suite


def test_the_suite_dispatches_retain_to_the_policy_not_a_model() -> None:
    suite = _suite()
    out = suite.predict(_rows(3, pressure=False), ActionType.RETAIN)
    assert np.allclose(out, 0.8), "retain must not be scored by a fitted model"


def test_the_suite_dispatches_learnable_types_to_their_models() -> None:
    suite = _suite()
    assert np.allclose(suite.predict(_rows(3), ActionType.PASS), 0.5)


def test_a_missing_model_raises_rather_than_guessing() -> None:
    suite = _suite()
    del suite.models[ActionType.SHOOT.value]
    with pytest.raises(KeyError, match="no success model"):
        suite.predict(_rows(2), ActionType.SHOOT)


def test_the_suite_reports_the_retain_policy_alongside_the_models() -> None:
    described = _suite().as_dict()
    assert described["retain_policy"]["mode"] == "base_rate"
    assert described["retention_base_rate"] == pytest.approx(0.8)
    assert set(described["models"]) == {"pass", "carry", "shoot"}


# --------------------------------------------------------------------------- #
# xG against StatsBomb's own
# --------------------------------------------------------------------------- #


def test_our_xg_is_compared_against_statsbomb_on_identical_rows() -> None:
    rng = np.random.default_rng(7)
    frame = _labelled(n=800, base_rate=0.1, seed=7)
    frame["statsbomb_xg"] = np.clip(
        frame["success"] * 0.3 + rng.normal(0.1, 0.05, len(frame)), 0.01, 0.99
    )
    model = suc.SuccessModel(action_type=ActionType.SHOOT, base_rate=0.1)
    out = suc.compare_to_statsbomb_xg(model, {"validation": frame})
    entry = out["validation"]
    assert entry["n"] == 800
    assert {"ours_brier", "statsbomb_brier", "correlation"} <= set(entry)
    # A base-rate head is constant, so the correlation is not computable --
    # reported as None rather than as a NaN smuggled into the JSON.
    assert entry["correlation"] is None


def test_the_reference_correlation_is_computed_when_both_vary() -> None:
    rng = np.random.default_rng(9)
    frame = _labelled(n=600, base_rate=0.1, seed=9)
    frame["statsbomb_xg"] = np.clip(rng.random(len(frame)), 0.01, 0.99)
    model = suc.train_success_model(
        ActionType.SHOOT, _labelled(n=2000, base_rate=0.1, seed=10), {}
    )
    out = suc.compare_to_statsbomb_xg(model, {"validation": frame})
    assert isinstance(out["validation"]["correlation"], float)


def test_shots_without_a_statsbomb_reference_are_dropped_not_zero_filled() -> None:
    """A missing reference is missing; filling it with zero would invent an xG."""
    frame = _labelled(n=100, base_rate=0.1, seed=8)
    frame["statsbomb_xg"] = np.nan
    model = suc.SuccessModel(action_type=ActionType.SHOOT, base_rate=0.1)
    assert suc.compare_to_statsbomb_xg(model, {"validation": frame}) == {}
