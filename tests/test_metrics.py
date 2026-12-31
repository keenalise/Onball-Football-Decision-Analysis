"""Tests for the probabilistic evaluation metrics.

Several of these pin down properties that are easy to get subtly wrong and that
would quietly distort every reported result: that Brier is a proper scoring rule,
that a perfectly-ranking but badly-calibrated model is caught, and that the
baseline a Brier score is compared against is the *training* base rate.
"""

from __future__ import annotations

import numpy as np
import pytest

from beyond_the_result.evaluation import metrics as m

# --------------------------------------------------------------------------- #
# Input validation
# --------------------------------------------------------------------------- #


def test_shape_mismatch_is_rejected() -> None:
    with pytest.raises(m.MetricInputError):
        m.brier_score(np.array([0, 1]), np.array([0.5]))


def test_empty_input_is_rejected() -> None:
    with pytest.raises(m.MetricInputError):
        m.brier_score(np.array([]), np.array([]))


def test_probabilities_outside_the_unit_interval_are_rejected() -> None:
    with pytest.raises(m.MetricInputError):
        m.brier_score(np.array([0, 1]), np.array([0.5, 1.5]))


def test_non_binary_labels_are_rejected() -> None:
    with pytest.raises(m.MetricInputError):
        m.brier_score(np.array([0, 2]), np.array([0.5, 0.5]))


# --------------------------------------------------------------------------- #
# Brier
# --------------------------------------------------------------------------- #


def test_brier_is_zero_for_perfect_predictions() -> None:
    assert m.brier_score(np.array([0, 1, 1]), np.array([0.0, 1.0, 1.0])) == pytest.approx(0.0)


def test_brier_is_one_for_confidently_wrong_predictions() -> None:
    assert m.brier_score(np.array([0, 1]), np.array([1.0, 0.0])) == pytest.approx(1.0)


def test_brier_is_a_proper_scoring_rule() -> None:
    """Minimised by the honest probability, not by a shaded one.

    With a true rate of 0.3, predicting 0.3 must beat both 0.2 and 0.4.
    """
    rng = np.random.default_rng(0)
    y = (rng.random(20000) < 0.3).astype(int)
    honest = m.brier_score(y, np.full(y.shape, 0.3))
    assert honest < m.brier_score(y, np.full(y.shape, 0.2))
    assert honest < m.brier_score(y, np.full(y.shape, 0.4))


# --------------------------------------------------------------------------- #
# Calibration
# --------------------------------------------------------------------------- #


def test_calibration_in_the_large_is_zero_when_mean_matches_base_rate() -> None:
    y = np.array([0, 0, 1, 1])
    assert m.calibration_in_the_large(y, np.full(4, 0.5)) == pytest.approx(0.0)


def test_calibration_in_the_large_is_positive_when_over_confident() -> None:
    y = np.array([0, 0, 0, 1])  # base rate 0.25
    assert m.calibration_in_the_large(y, np.full(4, 0.9)) > 0


def test_perfect_ranking_can_still_be_badly_calibrated() -> None:
    """The failure mode that matters most for this project.

    A model that ranks perfectly but is systematically over-confident has
    AUC 1.0 and a terrible ECE. If only AUC were reported it would look ideal,
    while corrupting every downstream Q-hat.
    """
    y = np.array([0] * 50 + [1] * 50)
    p = np.array([0.40] * 50 + [0.60] * 50)  # ranks perfectly
    assert m.roc_auc(y, p) == pytest.approx(1.0)
    assert m.expected_calibration_error(y, p) > 0.3


def test_ece_is_near_zero_for_a_well_calibrated_model() -> None:
    rng = np.random.default_rng(1)
    p = rng.uniform(0.05, 0.95, 50000)
    y = (rng.random(50000) < p).astype(int)
    assert m.expected_calibration_error(y, p) < 0.02


def test_calibration_curve_bins_cover_the_samples() -> None:
    rng = np.random.default_rng(2)
    p = rng.uniform(0, 1, 1000)
    y = (rng.random(1000) < p).astype(int)
    bins = m.calibration_curve(y, p, n_bins=10)
    assert sum(b.count for b in bins) == 1000
    assert all(b.lower <= b.mean_predicted <= b.upper for b in bins)


def test_probability_of_exactly_one_lands_in_the_final_bin() -> None:
    bins = m.calibration_curve(np.array([1, 1]), np.array([1.0, 1.0]), n_bins=10)
    assert len(bins) == 1
    assert bins[0].upper == pytest.approx(1.0)


# --------------------------------------------------------------------------- #
# AUC
# --------------------------------------------------------------------------- #


def test_auc_is_none_when_only_one_class_is_present() -> None:
    """Undefined, not zero. Returning a number would be a silent lie."""
    assert m.roc_auc(np.array([1, 1, 1]), np.array([0.2, 0.5, 0.9])) is None


def test_auc_is_half_for_random_predictions() -> None:
    rng = np.random.default_rng(3)
    y = rng.integers(0, 2, 10000)
    auc = m.roc_auc(y, rng.random(10000))
    assert auc is not None
    assert auc == pytest.approx(0.5, abs=0.03)


# --------------------------------------------------------------------------- #
# Report
# --------------------------------------------------------------------------- #


def test_report_collects_every_metric() -> None:
    rng = np.random.default_rng(4)
    p = rng.uniform(0, 1, 2000)
    y = (rng.random(2000) < p).astype(int)
    r = m.evaluate_probabilistic("test", y, p)
    assert r.n == 2000
    assert 0 <= r.brier <= 1
    assert r.roc_auc is not None
    assert r.bins
    assert set(r.as_dict()) >= {"brier", "log_loss", "roc_auc", "ece", "brier_skill_score"}


def test_skill_score_is_zero_for_a_base_rate_predictor() -> None:
    y = np.array([0] * 70 + [1] * 30)
    r = m.evaluate_probabilistic("base", y, np.full(100, 0.3))
    assert r.brier_skill_score == pytest.approx(0.0, abs=1e-9)


def test_skill_score_is_positive_for_a_useful_model() -> None:
    y = np.array([0] * 70 + [1] * 30)
    p = np.array([0.1] * 70 + [0.9] * 30)
    assert m.evaluate_probabilistic("good", y, p).brier_skill_score > 0.5


def test_baseline_rate_can_be_supplied_from_the_training_split() -> None:
    """Letting the reference see the test base rate would flatter every model."""
    y = np.array([0] * 90 + [1] * 10)  # test base rate 0.10
    using_test = m.evaluate_probabilistic("a", y, np.full(100, 0.3))
    using_train = m.evaluate_probabilistic("b", y, np.full(100, 0.3), baseline_rate=0.3)
    assert using_test.brier_baseline != using_train.brier_baseline


# --------------------------------------------------------------------------- #
# Bootstrap
# --------------------------------------------------------------------------- #


def test_bootstrap_interval_brackets_the_mean_and_is_reproducible() -> None:
    rng = np.random.default_rng(5)
    values = rng.normal(0.5, 0.1, 200)
    lo, hi = m.bootstrap_ci(values, n_resamples=500, seed=7)
    assert lo < values.mean() < hi
    assert (lo, hi) == m.bootstrap_ci(values, n_resamples=500, seed=7)


def test_wider_confidence_gives_a_wider_interval() -> None:
    rng = np.random.default_rng(6)
    values = rng.normal(0.5, 0.1, 200)
    lo95, hi95 = m.bootstrap_ci(values, n_resamples=500, confidence=0.95, seed=1)
    lo99, hi99 = m.bootstrap_ci(values, n_resamples=500, confidence=0.99, seed=1)
    assert (hi99 - lo99) > (hi95 - lo95)


# --------------------------------------------------------------------------- #
# Paired model comparison
# --------------------------------------------------------------------------- #


def _two_model_case(
    n_matches: int = 40, per_match: int = 50, edge: float = 0.0, seed: int = 0
) -> dict:
    """A synthetic pair where the challenger is better by a known margin."""
    rng = np.random.default_rng(seed)
    groups = np.repeat([f"m{i}" for i in range(n_matches)], per_match)
    truth = rng.random(n_matches * per_match) < 0.85
    # Match difficulty varies, which is exactly what pairing should cancel.
    difficulty = np.repeat(rng.uniform(0.0, 0.2, n_matches), per_match)
    incumbent = np.clip(0.85 - difficulty, 0.01, 0.99)
    challenger = np.clip(incumbent + edge * (truth * 2 - 1), 0.01, 0.99)
    return {
        "y_true": truth.astype(float),
        "incumbent_prob": incumbent,
        "challenger_prob": challenger,
        "groups": groups,
    }


def test_brier_by_group_matches_manual_means() -> None:
    y = np.array([1.0, 1.0, 0.0, 0.0])
    p = np.array([0.9, 0.8, 0.1, 0.4])
    groups = np.array(["a", "a", "b", "b"])
    means, unique = m.brier_by_group(y, p, groups)
    assert list(unique) == ["a", "b"]
    assert means[0] == pytest.approx(((0.1**2) + (0.2**2)) / 2)
    assert means[1] == pytest.approx(((0.1**2) + (0.4**2)) / 2)


def test_group_order_is_stable_so_two_models_align() -> None:
    """Pairing is only valid if both vectors index the same matches."""
    y = np.array([1.0, 0.0, 1.0, 0.0])
    groups = np.array(["z", "a", "z", "a"])
    _, first = m.brier_by_group(y, np.array([0.5] * 4), groups)
    _, second = m.brier_by_group(y, np.array([0.7] * 4), groups)
    assert list(first) == list(second) == ["a", "z"]


def test_a_clearly_better_challenger_wins() -> None:
    case = _two_model_case(edge=0.10, seed=1)
    result = m.compare_models(
        incumbent="gbm", challenger="deep_sets", **case
    )
    assert result.delta < 0, "the challenger should have the lower Brier"
    assert result.challenger_wins
    assert not result.inconclusive
    assert result.verdict() == "deep_sets beats gbm"


def test_two_identical_models_are_inconclusive() -> None:
    """Zero difference must not be reported as a win in either direction."""
    case = _two_model_case(edge=0.0, seed=2)
    result = m.compare_models(incumbent="a", challenger="b", **case)
    assert result.delta == pytest.approx(0.0)
    assert result.inconclusive
    assert not result.challenger_wins
    assert "inconclusive" in result.verdict()


def test_a_worse_challenger_loses() -> None:
    case = _two_model_case(edge=-0.10, seed=3)
    result = m.compare_models(incumbent="gbm", challenger="weak", **case)
    assert result.delta > 0
    assert not result.challenger_wins
    assert result.ci_low > 0
    assert result.verdict() == "gbm beats weak"


def test_the_interval_brackets_the_point_estimate() -> None:
    case = _two_model_case(edge=0.05, seed=4)
    result = m.compare_models(incumbent="a", challenger="b", **case)
    assert result.ci_low <= result.delta <= result.ci_high


def test_resampling_is_over_matches_not_actions() -> None:
    """With the same rows split into fewer matches the interval must widen:
    fewer independent units, less certainty."""
    many = m.compare_models(
        incumbent="a", challenger="b", **_two_model_case(n_matches=60, per_match=20, edge=0.03, seed=5)
    )
    few = m.compare_models(
        incumbent="a", challenger="b", **_two_model_case(n_matches=6, per_match=200, edge=0.03, seed=5)
    )
    assert (few.ci_high - few.ci_low) > (many.ci_high - many.ci_low)


def test_group_count_mismatch_raises() -> None:
    with pytest.raises(m.MetricInputError, match="groups has"):
        m.brier_by_group(
            np.array([1.0, 0.0]), np.array([0.5, 0.5]), np.array(["a"])
        )


def test_comparison_is_serialisable() -> None:
    result = m.compare_models(
        incumbent="a", challenger="b", **_two_model_case(edge=0.05, seed=6)
    )
    d = result.as_dict()
    assert d["challenger_wins"] is True
    assert set(d) >= {"delta_brier", "ci_low", "ci_high", "n_groups", "n_rows"}
