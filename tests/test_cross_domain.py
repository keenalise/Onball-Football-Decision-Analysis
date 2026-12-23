"""Tests for the visibility-matched cross-domain comparison (RQ4 / O8).

The ethical stake here is explicit in CONTEXT.md §18.3: women's matches have
systematically worse freeze-frame coverage, so reporting a coverage difference
as if it were a football difference "would be a real harm". The tests therefore
check both directions:

1. When a domain gap is **entirely** an artefact of visibility, the matched
   comparison must remove it and the verdict must say so.
2. When a gap is **genuine** and visibility is equal, matching must leave it
   alone — a method that erased real differences would be just as wrong.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.evaluation import cross_domain as cd


def _domain(
    n: int = 4000,
    *,
    visibility_mean: float = 8.3,
    effect_per_opponent: float = 0.0,
    offset: float = 0.0,
    n_matches: int = 20,
    seed: int = 0,
) -> pd.DataFrame:
    """Rows whose metric optionally depends on how much was visible.

    ``effect_per_opponent`` makes the metric a function of visibility, which is
    what creates a spurious domain gap when the two domains differ in coverage.
    """
    rng = np.random.default_rng(seed)
    visible = np.clip(
        rng.normal(visibility_mean, 2.0, n).round(), 0, 11
    ).astype(int)
    value = offset + effect_per_opponent * visible + rng.normal(0, 0.01, n)
    return pd.DataFrame(
        {
            "dq": value,
            "n_visible_opponents": visible,
            "match_id": [f"m{i % n_matches}" for i in range(n)],
        }
    )


# --------------------------------------------------------------------------- #
# Strata
# --------------------------------------------------------------------------- #


def test_every_opponent_count_lands_in_a_stratum() -> None:
    labels = cd.visibility_stratum(np.arange(0, 12))
    assert all(label is not None for label in labels)
    assert len(set(labels)) > 1


def test_strata_are_ordered_and_contiguous() -> None:
    labels = cd.visibility_stratum(np.array([0, 4, 5, 6, 7, 8, 9, 11]))
    assert labels[0] == labels[1], "0 and 4 share the lowest band"
    assert labels[2] != labels[1], "5 starts a new band"


# --------------------------------------------------------------------------- #
# A gap that is purely a coverage artefact
# --------------------------------------------------------------------------- #


def test_a_visibility_driven_gap_is_removed_by_matching() -> None:
    """The metric depends only on visibility, and the domains differ only in
    coverage, so the entire gap is an artefact and matching must remove it."""
    reference = _domain(visibility_mean=8.3, effect_per_opponent=0.01, seed=1)
    target = _domain(visibility_mean=7.1, effect_per_opponent=0.01, seed=2)
    result = cd.compare_domains(reference, target, min_stratum_rows=50)

    assert abs(result.raw_gap) > 1e-3, "fixture produced no raw gap"
    assert result.gap_is_significant
    assert abs(result.matched_gap) < abs(result.raw_gap)
    share = result.share_explained_by_visibility
    assert share is not None and share > 0.7


# --------------------------------------------------------------------------- #
# Attribution must be gated on the gap existing at all
# --------------------------------------------------------------------------- #


def test_no_attribution_is_made_when_the_interval_straddles_zero() -> None:
    """The regression that motivated the gate: a ratio over a gap whose interval
    includes zero produced percentages like "1952% of the gap disappears"."""
    reference = _domain(visibility_mean=8.3, seed=30)
    target = _domain(visibility_mean=7.1, seed=31)
    result = cd.compare_domains(reference, target, min_stratum_rows=50)
    assert not result.gap_is_significant
    assert result.share_explained_by_visibility is None
    assert "nothing to attribute" in result.verdict()
    assert "includes zero" in result.verdict()


def test_a_widened_gap_is_reported_as_widened_not_as_a_negative_share() -> None:
    """When matching moves the gap away from zero, coverage was masking it --
    which is not a "share explained" and must not be printed as one."""
    result = cd.CrossDomainResult(
        value_column="dq",
        reference_domain="men",
        target_domain="women",
        raw_reference_mean=0.0,
        raw_target_mean=-0.035,
        matched_target_mean=-0.048,
        gap_ci=(-0.040, -0.030),
    )
    assert result.gap_is_significant
    assert result.matching_widens_the_gap
    assert result.share_explained_by_visibility is None
    assert "WIDENS" in result.verdict()
    assert "masking the difference" in result.verdict()


def test_a_gap_with_no_interval_is_not_treated_as_significant() -> None:
    result = cd.CrossDomainResult(
        value_column="dq",
        reference_domain="men",
        target_domain="women",
        raw_reference_mean=0.0,
        raw_target_mean=0.05,
        matched_target_mean=0.01,
        gap_ci=None,
    )
    assert not result.gap_is_significant
    assert "no interval could be computed" in result.verdict()


def test_the_verdict_names_a_coverage_artefact_plainly() -> None:
    reference = _domain(visibility_mean=8.3, effect_per_opponent=0.01, seed=3)
    target = _domain(visibility_mean=7.1, effect_per_opponent=0.01, seed=4)
    verdict = cd.compare_domains(reference, target, min_stratum_rows=50).verdict()
    assert "data-coverage artefact" in verdict
    assert "not a football difference" in verdict


# --------------------------------------------------------------------------- #
# A genuine gap that matching must not erase
# --------------------------------------------------------------------------- #


def test_a_genuine_gap_survives_matching() -> None:
    """A method that removed real differences would be as wrong as one that
    reported artefacts."""
    reference = _domain(visibility_mean=8.0, offset=0.0, seed=5)
    target = _domain(visibility_mean=8.0, offset=0.05, seed=6)
    result = cd.compare_domains(reference, target, min_stratum_rows=50)

    assert result.gap_is_significant
    assert result.raw_gap == pytest.approx(0.05, abs=0.01)
    # The gap must survive matching essentially intact. Whether the residual
    # lands a hair above or below the raw value is noise, so the assertion is on
    # the magnitude surviving, not on the sign of the tiny difference.
    assert result.matched_gap == pytest.approx(result.raw_gap, abs=0.005)
    share = result.share_explained_by_visibility
    assert share is None or abs(share) < 0.2


def test_the_verdict_reports_a_surviving_gap() -> None:
    reference = _domain(visibility_mean=8.0, offset=0.0, seed=7)
    target = _domain(visibility_mean=8.0, offset=0.05, seed=8)
    verdict = cd.compare_domains(reference, target, min_stratum_rows=50).verdict()
    # Either phrasing is correct for a gap that survives matching: it remains,
    # or matching nudged it further out. What must not happen is the gap being
    # explained away.
    assert "remains" in verdict or "WIDENS" in verdict
    assert "artefact" not in verdict


def test_an_identical_pair_attributes_nothing() -> None:
    """Dividing a tiny gap by a tiny gap would manufacture a headline."""
    identical = _domain(visibility_mean=8.0, seed=9)
    result = cd.compare_domains(identical, identical.copy(), min_stratum_rows=50)
    assert not result.gap_is_significant
    assert result.share_explained_by_visibility is None
    assert "nothing to attribute" in result.verdict()


# --------------------------------------------------------------------------- #
# Weighting mechanics
# --------------------------------------------------------------------------- #


def test_matching_uses_the_reference_domains_distribution() -> None:
    reference = _domain(visibility_mean=8.3, seed=10)
    target = _domain(visibility_mean=7.1, seed=11)
    result = cd.compare_domains(reference, target, min_stratum_rows=50)
    total = sum(s.reference_share for s in result.strata)
    assert 0.0 < total <= 1.0 + 1e-9
    for stratum in result.strata:
        assert stratum.reference_share >= 0.0


def test_thin_strata_are_dropped_and_reported() -> None:
    """A stratum with almost no rows in one domain would carry a wild weight."""
    reference = _domain(visibility_mean=8.3, seed=12)
    target = _domain(visibility_mean=7.1, seed=13)
    # High enough to drop the sparse low-visibility bands, low enough that the
    # populated ones survive.
    result = cd.compare_domains(reference, target, min_stratum_rows=1000)
    assert result.dropped_strata, "expected at least one thin band to be dropped"
    assert result.strata, "expected the populated bands to survive"


def test_dropping_every_stratum_raises_rather_than_reporting_an_empty_match() -> None:
    reference = _domain(visibility_mean=8.3, seed=12)
    target = _domain(visibility_mean=7.1, seed=13)
    with pytest.raises(cd.NoOverlapError):
        cd.compare_domains(reference, target, min_stratum_rows=10_000)


def test_stratum_labels_state_the_counts_they_contain() -> None:
    """Bands are exclusive at the lower edge, so with bins (4, 6, 8, 11) the
    second band holds 5 and 6 and must not be labelled "4-6"."""
    labels = cd.visibility_stratum(np.array([4, 5, 6, 7, 8]))
    assert labels[0] == "0-4"
    assert labels[1] == labels[2] == "5-6"
    assert labels[3] == labels[4] == "7-8"


def test_no_overlapping_stratum_raises_rather_than_returning_a_number() -> None:
    reference = _domain(n=500, visibility_mean=11.0, seed=14)
    target = _domain(n=500, visibility_mean=0.0, seed=15)
    with pytest.raises(cd.NoOverlapError):
        cd.compare_domains(reference, target, min_stratum_rows=400)


def test_the_matched_mean_renormalises_over_surviving_strata() -> None:
    """Otherwise a dropped band silently shrinks the matched mean toward zero."""
    reference = _domain(visibility_mean=8.0, offset=0.05, seed=16)
    target = _domain(visibility_mean=8.0, offset=0.05, seed=17)
    result = cd.compare_domains(reference, target, min_stratum_rows=50)
    assert result.matched_target_mean == pytest.approx(0.05, abs=0.01)


# --------------------------------------------------------------------------- #
# Intervals and reporting
# --------------------------------------------------------------------------- #


def test_the_interval_resamples_matches_not_actions() -> None:
    reference = _domain(visibility_mean=8.0, seed=18)
    target = _domain(visibility_mean=8.0, offset=0.05, n_matches=25, seed=19)
    result = cd.compare_domains(reference, target, min_stratum_rows=50)
    assert result.gap_ci is not None
    assert result.gap_ci[0] <= result.raw_gap <= result.gap_ci[1]


def test_too_few_groups_gives_no_interval_rather_than_a_false_one() -> None:
    reference = _domain(visibility_mean=8.0, seed=20)
    target = _domain(visibility_mean=8.0, n_matches=2, seed=21)
    result = cd.compare_domains(reference, target, min_stratum_rows=50)
    assert result.gap_ci is None
    assert any("no interval" in n for n in result.notes)


def test_an_empty_domain_is_reported_not_crashed() -> None:
    reference = _domain(seed=22)
    empty = reference.iloc[0:0]
    result = cd.compare_domains(reference, empty)
    assert result.notes == ["one domain is empty"]


def test_the_result_is_serialisable_and_records_both_gaps() -> None:
    reference = _domain(visibility_mean=8.3, effect_per_opponent=0.01, seed=23)
    target = _domain(visibility_mean=7.1, effect_per_opponent=0.01, seed=24)
    d = cd.compare_domains(reference, target, min_stratum_rows=50).as_dict()
    assert "raw_gap" in d and "matched_gap" in d
    assert d["reference_mean_visible_opponents"] > d["target_mean_visible_opponents"]
    assert "share_of_gap_explained_by_visibility" in d
