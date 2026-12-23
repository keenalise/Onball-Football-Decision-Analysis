"""Tests for the split-design leakage demonstration (§13.4).

The numbers this module produces for the random designs are measurements of an
*error*, produced by deliberately pooling evaluation data into training. The
most important property tested here is that they are marked as such: a reader
or a future script must not be able to pick them up as model performance.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.evaluation import leakage as leak
from beyond_the_result.features.extraction import FEATURE_COLUMNS


def _pooled(n_matches: int = 40, per_match: int = 120, seed: int = 0) -> pd.DataFrame:
    """Rows with a per-match effect, so match-level leakage has something to leak."""
    rng = np.random.default_rng(seed)
    rows = []
    for m in range(n_matches):
        # A match-specific offset: learnable only if the match is seen in training.
        offset = rng.normal(0, 1.5)
        for _ in range(per_match):
            row = {name: float(rng.normal()) for name in FEATURE_COLUMNS}
            row["match_id"] = f"m{m}"
            row["_offset"] = offset
            rows.append(row)
    frame = pd.DataFrame(rows)
    logit = frame["_offset"] + frame[FEATURE_COLUMNS[5]]
    frame["success"] = (rng.random(len(frame)) < 1 / (1 + np.exp(-logit))).astype(int)
    return frame.drop(columns=["_offset"])


# --------------------------------------------------------------------------- #
# Feature sets
# --------------------------------------------------------------------------- #


def test_the_freeze_frame_columns_are_a_subset_of_the_feature_set() -> None:
    assert set(leak.FREEZE_FRAME_COLUMNS) <= set(FEATURE_COLUMNS)


def test_the_two_feature_sets_partition_the_features() -> None:
    """Otherwise the ablation would remove more or less than the 360 data."""
    assert not set(leak.FREEZE_FRAME_COLUMNS) & set(leak.EVENT_ONLY_COLUMNS)
    assert set(leak.FREEZE_FRAME_COLUMNS) | set(leak.EVENT_ONLY_COLUMNS) == set(
        FEATURE_COLUMNS
    )


def test_the_visibility_covariates_count_as_freeze_frame_features() -> None:
    """They exist only because a 360 frame does."""
    for name in ("has_frame", "n_visible_opponents", "target_visible"):
        assert name in leak.FREEZE_FRAME_COLUMNS


# --------------------------------------------------------------------------- #
# Split construction
# --------------------------------------------------------------------------- #


def test_a_match_level_split_never_divides_a_match() -> None:
    frame = _pooled(seed=1)
    train, test = leak.make_split(frame, "random_match", seed=1)
    train_matches = set(frame.loc[train, "match_id"])
    test_matches = set(frame.loc[test, "match_id"])
    assert not train_matches & test_matches


def test_the_action_level_split_does_divide_matches() -> None:
    """That is precisely what makes it the forbidden design."""
    frame = _pooled(seed=2)
    train, test = leak.make_split(frame, "random_action", seed=2)
    train_matches = set(frame.loc[train, "match_id"])
    test_matches = set(frame.loc[test, "match_id"])
    assert len(train_matches & test_matches) > 0


def test_the_chronological_design_reproduces_the_projects_own_boundary() -> None:
    frame = _pooled(seed=3)
    held_out = {"m0", "m1", "m2"}
    train, test = leak.make_split(
        frame, "chronological_match", chronological_test_matches=held_out
    )
    assert set(frame.loc[test, "match_id"]) == held_out
    assert not set(frame.loc[train, "match_id"]) & held_out


def test_the_chronological_design_refuses_to_invent_a_boundary() -> None:
    """Re-deriving a time split here would not reproduce CONTEXT.md §10."""
    with pytest.raises(ValueError, match="actual held-out matches"):
        leak.make_split(_pooled(seed=4), "chronological_match")


def test_splits_are_complementary_and_cover_every_row() -> None:
    frame = _pooled(seed=5)
    for design, kw in (
        ("random_match", {}),
        ("random_action", {}),
        ("chronological_match", {"chronological_test_matches": {"m0"}}),
    ):
        train, test = leak.make_split(frame, design, **kw)
        assert not (train & test).any()
        assert (train | test).all()


def test_an_unknown_design_raises() -> None:
    with pytest.raises(ValueError, match="unknown split design"):
        leak.make_split(_pooled(), "stratified_by_vibes")


def test_the_random_split_respects_the_requested_fraction() -> None:
    frame = _pooled(n_matches=40, seed=6)
    _, test = leak.make_split(frame, "random_match", test_fraction=0.25, seed=6)
    assert 0.15 < test.mean() < 0.35


def test_splits_are_reproducible_for_a_fixed_seed() -> None:
    frame = _pooled(seed=7)
    first = leak.make_split(frame, "random_match", seed=99)[1]
    second = leak.make_split(frame, "random_match", seed=99)[1]
    assert np.array_equal(first, second)


# --------------------------------------------------------------------------- #
# Honesty labelling -- the point of the module
# --------------------------------------------------------------------------- #


def test_the_leaky_designs_are_marked_as_not_results() -> None:
    frame = _pooled(n_matches=12, per_match=60, seed=8)
    train, test = leak.make_split(frame, "random_action", seed=8)
    result = leak.fit_and_score(
        frame, train, test, design="random_action", feature_set="all",
        columns=tuple(FEATURE_COLUMNS),
    )
    assert not result.is_honest
    assert "NOT a performance result" in result.as_dict()["warning"]


def test_the_chronological_design_is_marked_honest() -> None:
    frame = _pooled(n_matches=12, per_match=60, seed=9)
    train, test = leak.make_split(
        frame, "chronological_match", chronological_test_matches={"m0", "m1", "m2"}
    )
    result = leak.fit_and_score(
        frame, train, test, design="chronological_match", feature_set="all",
        columns=tuple(FEATURE_COLUMNS),
    )
    assert result.is_honest
    assert result.as_dict()["warning"] is None


def test_every_declared_leaky_design_is_a_real_design() -> None:
    assert set(leak.SPLIT_DESIGNS) >= leak.LEAKY_DESIGNS
    assert "chronological_match" not in leak.LEAKY_DESIGNS


# --------------------------------------------------------------------------- #
# Summaries
# --------------------------------------------------------------------------- #


def _result(design: str, brier: float, feature_set: str = "all") -> leak.LeakageResult:
    from beyond_the_result.evaluation.metrics import evaluate_probabilistic

    # Construct a report with a known Brier by hand.
    y = np.array([1, 0, 1, 0])
    p = np.full(4, 0.5)
    report = evaluate_probabilistic("x", y, p)
    object.__setattr__(report, "brier", brier)
    return leak.LeakageResult(
        design=design, feature_set=feature_set, n_train=100, n_test=50, report=report
    )


def test_the_summary_measures_apparent_improvement_against_the_honest_split() -> None:
    results = [
        _result("chronological_match", 0.09),
        _result("random_match", 0.08),
        _result("random_action", 0.05),
    ]
    summary = leak.leakage_summary(results)
    assert summary["chronological_brier"] == pytest.approx(0.09)
    assert summary["designs"]["random_action"]["apparent_improvement"] == pytest.approx(0.04)
    assert summary["designs"]["random_match"]["apparent_improvement"] == pytest.approx(0.01)


def test_a_leaky_design_that_scored_worse_is_reported_as_negative() -> None:
    """That would undermine the split design's justification, so it must surface
    rather than be hidden."""
    summary = leak.leakage_summary(
        [_result("chronological_match", 0.08), _result("random_match", 0.09)]
    )
    assert summary["designs"]["random_match"]["apparent_improvement"] < 0


def test_the_summary_is_unavailable_without_the_honest_reference() -> None:
    assert leak.leakage_summary([_result("random_match", 0.08)])["available"] is False


def test_the_feature_summary_compares_the_two_sets() -> None:
    results = [
        _result("chronological_match", 0.085, feature_set="all"),
        _result("chronological_match", 0.095, feature_set="event_only"),
    ]
    summary = leak.feature_set_summary(results)
    assert summary["brier_improvement"] == pytest.approx(0.010)
    assert summary["n_freeze_frame_features"] == len(leak.FREEZE_FRAME_COLUMNS)


def test_the_feature_summary_needs_both_sets() -> None:
    assert (
        leak.feature_set_summary([_result("chronological_match", 0.085)])["available"]
        is False
    )
