"""Tests for the visibility-degradation analysis (experiment E5).

E5 is the thesis's core claim, so the measurement has to be trustworthy before
any curve it produces is believed. Two properties are pinned down hardest:

1. **Skill is scored against each stratum's own base rate.** Poorly-visible
   strata have different completion rates, and raw Brier moves with the base
   rate, so without this the curve would partly measure "harder" rather than
   "less visible".
2. **The slope sign reads the intuitive way.** Positive Brier slope = the model
   gets worse as the camera sees less. A sign error here would invert the
   headline finding of the project.
"""

from __future__ import annotations

import itertools

import numpy as np
import pytest

from beyond_the_result.evaluation import degradation as deg
from beyond_the_result.evaluation.metrics import MetricInputError


def _case(
    n: int = 6000,
    *,
    sensitivity: float = 0.0,
    base_rate: float = 0.85,
    seed: int = 0,
) -> dict:
    """Synthetic predictions whose error grows with missing visibility.

    ``sensitivity=0`` is a model indifferent to occlusion; larger values make it
    progressively worse as fewer opponents are visible.
    """
    rng = np.random.default_rng(seed)
    visible = rng.integers(0, 12, size=n)
    truth = (rng.random(n) < base_rate).astype(float)
    unseen = 11 - visible
    # Noise injected into the probability, scaled by how much is unseen.
    noise = rng.normal(0.0, 1.0, n) * sensitivity * unseen / 11.0
    probability = np.clip(truth * 0.8 + 0.1 + noise, 0.01, 0.99)
    return {
        "y_true": truth,
        "y_prob": probability,
        "visible_opponents": visible,
    }


# --------------------------------------------------------------------------- #
# Binning
# --------------------------------------------------------------------------- #


def test_bins_are_contiguous_and_cover_every_count() -> None:
    edges = deg._bin_edges(deg.DEFAULT_BINS)
    assert edges[0][0] == 0
    assert edges[-1][1] == 11, "11 opponents is the maximum possible"
    for (_, upper), (lower, _) in itertools.pairwise(edges):
        assert lower == upper + 1, "a gap or overlap between strata"


def test_every_row_lands_in_exactly_one_stratum() -> None:
    curve = deg.degradation_curve(model="m", split="s", **_case(), min_rows=1)
    assert sum(s.n for s in curve.strata) == 6000


def test_thin_strata_are_dropped_rather_than_reported_as_noise() -> None:
    case = _case(n=400)
    # One row per count cannot support a Brier estimate.
    curve = deg.degradation_curve(model="m", split="s", **case, min_rows=100_000)
    assert curve.strata == []
    assert curve.brier_slope == 0.0


# --------------------------------------------------------------------------- #
# Skill is base-rate adjusted
# --------------------------------------------------------------------------- #


def test_skill_is_scored_against_each_stratum_own_base_rate() -> None:
    """A stratum that is merely harder must not read as a model failure."""
    curve = deg.degradation_curve(model="m", split="s", **_case(sensitivity=0.0), min_rows=50)
    for stratum in curve.strata:
        reference = stratum.base_rate * (1 - stratum.base_rate)
        expected = 1.0 - stratum.brier / reference
        assert stratum.skill == pytest.approx(expected, abs=1e-6)


def test_a_model_indifferent_to_visibility_has_a_flat_skill_slope() -> None:
    curve = deg.degradation_curve(model="flat", split="s", **_case(sensitivity=0.0), min_rows=50)
    assert abs(curve.skill_slope) < 0.02, (
        f"a visibility-indifferent model showed slope {curve.skill_slope:.4f}"
    )


# --------------------------------------------------------------------------- #
# Slope direction -- a sign error here would invert the headline finding
# --------------------------------------------------------------------------- #


def test_a_fragile_model_has_a_positive_brier_slope() -> None:
    """Positive = worse as the camera sees less. This is the sign convention the
    whole of E5 is reported in."""
    curve = deg.degradation_curve(
        model="fragile", split="s", **_case(sensitivity=0.9, seed=1), min_rows=50
    )
    assert curve.brier_slope > 0.0
    assert curve.skill_slope < 0.0, "skill must fall as visibility falls"


def test_the_fragile_model_degrades_more_than_the_robust_one() -> None:
    robust = deg.degradation_curve(
        model="robust", split="s", **_case(sensitivity=0.0, seed=2), min_rows=50
    )
    fragile = deg.degradation_curve(
        model="fragile", split="s", **_case(sensitivity=0.9, seed=2), min_rows=50
    )
    assert fragile.skill_range > robust.skill_range
    assert fragile.brier_slope > robust.brier_slope


def test_best_and_worst_strata_are_identified_by_skill() -> None:
    curve = deg.degradation_curve(
        model="fragile", split="s", **_case(sensitivity=0.9, seed=3), min_rows=50
    )
    assert curve.best is not None and curve.worst is not None
    assert curve.best.skill >= curve.worst.skill
    assert curve.skill_range == pytest.approx(curve.best.skill - curve.worst.skill)


# --------------------------------------------------------------------------- #
# Comparison across models
# --------------------------------------------------------------------------- #


def test_models_are_ranked_by_robustness_not_by_absolute_score() -> None:
    """A model can be the most accurate overall and still the most fragile; E5
    is about the second property."""
    robust = deg.degradation_curve(
        model="robust", split="test", **_case(sensitivity=0.05, seed=4), min_rows=50
    )
    fragile = deg.degradation_curve(
        model="fragile", split="test", **_case(sensitivity=0.9, seed=4), min_rows=50
    )
    ranked = deg.compare_degradation([fragile, robust])
    assert ranked["ranked_by_skill_range"] == ["robust", "fragile"]


def test_the_ranking_does_not_declare_a_winner() -> None:
    """The ranking is point estimates with no interval. Naming a "most robust"
    model from them would be exactly the claim AGENTS.md §2.6 forbids."""
    curves = [
        deg.degradation_curve(model=n, split="test", **_case(sensitivity=v, seed=8), min_rows=50)
        for n, v in (("a", 0.1), ("b", 0.9))
    ]
    ranked = deg.compare_degradation(curves)
    assert "most_robust" not in ranked
    assert "least_robust" not in ranked
    assert "ranked_by_skill_range" in ranked


# --------------------------------------------------------------------------- #
# Monotonicity -- a linear slope is only a summary of a monotonic curve
# --------------------------------------------------------------------------- #


def _curve_from_skills(skills: list[float]) -> deg.DegradationCurve:
    strata = [
        deg.Stratum(
            label=str(i), lower=i, upper=i, n=500, base_rate=0.85,
            brier=0.1, ece=0.01, roc_auc=0.9, skill=value, mean_visible=float(i),
        )
        for i, value in enumerate(skills)
    ]
    return deg.DegradationCurve(
        model="m", split="s", strata=strata, brier_slope=0.0, skill_slope=0.0
    )


def test_a_monotonic_curve_is_recognised() -> None:
    assert _curve_from_skills([0.5, 0.4, 0.3, 0.2]).is_monotonic
    assert _curve_from_skills([0.2, 0.3, 0.4, 0.5]).is_monotonic


def test_a_u_shaped_curve_is_flagged_non_monotonic() -> None:
    """The measured curves on this corpus are U-shaped: skill is highest at both
    extremes and lowest in the middle. A least-squares slope through that is not
    a summary of anything, and its sign flips between splits."""
    curve = _curve_from_skills([0.38, 0.33, 0.34, 0.32, 0.35, 0.38])
    assert not curve.is_monotonic
    assert not curve.slope_is_interpretable


def test_the_serialised_curve_carries_the_monotonicity_flag() -> None:
    """A reader must not be able to pick the slope out of the JSON without also
    seeing whether it means anything."""
    d = _curve_from_skills([0.38, 0.33, 0.34, 0.32, 0.35, 0.38]).as_dict()
    assert d["is_monotonic"] is False
    assert d["slope_is_interpretable"] is False
    assert "brier_slope_per_opponent_unseen" in d


def test_lowest_visibility_stratum_is_distinct_from_lowest_skill() -> None:
    """With a U-shaped curve the least-visible band is not the worst-scoring one,
    and the occlusion argument is about the former."""
    curve = _curve_from_skills([0.38, 0.33, 0.32, 0.40])
    assert curve.worst_visibility_stratum is not None
    assert curve.worst_visibility_stratum.mean_visible == 0.0
    assert curve.worst is not None
    assert curve.worst.skill == pytest.approx(0.32)
    assert curve.worst_visibility_stratum.skill == pytest.approx(0.38)


def test_all_monotonic_is_reported_for_the_group() -> None:
    bent = _curve_from_skills([0.38, 0.33, 0.34, 0.32, 0.35, 0.38])
    straight = _curve_from_skills([0.5, 0.4, 0.3, 0.2])
    assert deg.compare_degradation([bent, straight])["all_monotonic"] is False
    assert deg.compare_degradation([straight])["all_monotonic"] is True


# --------------------------------------------------------------------------- #
# Stratum selection
# --------------------------------------------------------------------------- #


def test_stratum_mask_selects_an_inclusive_band() -> None:
    visibility = np.array([0, 3, 4, 5, 11])
    mask = deg.stratum_mask(visibility, 0, 4)
    assert list(mask) == [True, True, True, False, False]


def test_stratum_mask_handles_an_empty_band() -> None:
    assert not deg.stratum_mask(np.array([7, 8, 9]), 0, 4).any()


def test_comparing_across_splits_is_refused() -> None:
    """Visibility is confounded with competition and gender; a cross-split curve
    would measure the confound instead of the model."""
    a = deg.degradation_curve(model="m", split="test_in_domain", **_case(seed=5), min_rows=50)
    b = deg.degradation_curve(model="m", split="test_cross_domain", **_case(seed=6), min_rows=50)
    with pytest.raises(ValueError, match="within one split"):
        deg.compare_degradation([a, b])


def test_an_empty_comparison_is_handled() -> None:
    assert deg.compare_degradation([])["most_robust"] is None


# --------------------------------------------------------------------------- #
# Input validation and serialisation
# --------------------------------------------------------------------------- #


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(MetricInputError, match="mismatched lengths"):
        deg.degradation_curve(
            model="m",
            split="s",
            y_true=np.array([1.0, 0.0]),
            y_prob=np.array([0.5, 0.5]),
            visible_opponents=np.array([3]),
        )


def test_the_curve_is_serialisable() -> None:
    curve = deg.degradation_curve(model="m", split="s", **_case(seed=7), min_rows=50)
    d = curve.as_dict()
    assert d["model"] == "m"
    assert "brier_slope_per_opponent_unseen" in d
    assert len(d["strata"]) == len(curve.strata)
    assert all("mean_visible" in s for s in d["strata"])
