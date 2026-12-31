"""Tests for tensor assembly.

The load-bearing guarantee here is that the gradient-boosting baseline can be
re-scored on **exactly** the rows the set models see. The set models drop
frameless decisions; the Phase 2 baseline numbers were measured over all
observed passes. Comparing those two directly would compare two populations, so
`TensorBundle.baseline_frame` must reassemble the 29 GBM features from the same
rows, by name, with nothing lost or reordered.
"""

from __future__ import annotations

import numpy as np
import pytest

from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models import tokens as tok
from beyond_the_result.models.dataset import MAX_PLAYERS, ContextScaler, TensorBundle


def _bundle(n: int = 6, seed: int = 0) -> TensorBundle:
    rng = np.random.default_rng(seed)
    return TensorBundle(
        tokens=rng.normal(0, 1, (n, MAX_PLAYERS, tok.TOKEN_DIM)).astype(np.float32),
        mask=rng.random((n, MAX_PLAYERS)) < 0.6,
        context=rng.normal(0, 1, (n, tok.CONTEXT_DIM)).astype(np.float32),
        labels=(rng.random(n) < 0.85).astype(np.float32),
        match_id=np.array([f"m{i % 3}" for i in range(n)]),
        aggregates=rng.normal(0, 1, (n, 4)).astype(np.float32),
        n_rows_before_frame_filter=n + 4,
    )


# --------------------------------------------------------------------------- #
# The fair-comparison contract
# --------------------------------------------------------------------------- #


def test_baseline_frame_restores_every_gbm_feature() -> None:
    frame = _bundle().baseline_frame()
    assert list(frame.columns) == [*FEATURE_COLUMNS, "success", "match_id"]


def test_baseline_frame_round_trips_values_by_name() -> None:
    """A positional reassembly would silently scramble the columns."""
    bundle = _bundle(seed=3)
    frame = bundle.baseline_frame()
    for i, name in enumerate(tok.CONTEXT_COLUMNS):
        assert np.allclose(frame[name].to_numpy(), bundle.context[:, i])
    for i, name in enumerate(tok.AGGREGATE_COLUMNS):
        assert np.allclose(frame[name].to_numpy(), bundle.aggregates[:, i])


def test_baseline_frame_carries_the_same_labels_and_rows() -> None:
    bundle = _bundle(seed=4)
    frame = bundle.baseline_frame()
    assert len(frame) == len(bundle)
    assert np.allclose(frame["success"].to_numpy(), bundle.labels)
    assert list(frame["match_id"]) == list(bundle.match_id)


def test_context_and_aggregates_partition_the_gbm_feature_set() -> None:
    """If they overlapped, a feature would be double-counted; if they left a gap,
    the re-scored baseline would be a different, weaker model."""
    assert not set(tok.CONTEXT_COLUMNS) & set(tok.AGGREGATE_COLUMNS)
    assert set(tok.CONTEXT_COLUMNS) | set(tok.AGGREGATE_COLUMNS) == set(FEATURE_COLUMNS)


# --------------------------------------------------------------------------- #
# Bundle bookkeeping
# --------------------------------------------------------------------------- #


def test_summary_records_what_the_frame_filter_removed() -> None:
    """The filtered row count must stay visible, so the subset is reported
    rather than quietly assumed."""
    summary = _bundle(n=6).summary()
    assert summary["rows"] == 6
    assert summary["rows_before_frame_filter"] == 10


def test_base_rate_and_mean_players_are_measured_not_assumed() -> None:
    bundle = _bundle(n=20, seed=5)
    assert bundle.base_rate == pytest.approx(bundle.labels.mean())
    assert bundle.mean_players == pytest.approx(bundle.mask.sum(axis=1).mean())


def test_match_id_is_retained_for_match_level_resampling() -> None:
    """Bootstrap intervals resample matches, not actions (AGENTS.md §2.6)."""
    bundle = _bundle(n=9)
    assert len(bundle.match_id) == len(bundle)
    assert len(set(bundle.match_id)) > 1


def test_scaled_context_leaves_the_bundle_untouched() -> None:
    bundle = _bundle(seed=6)
    original = bundle.context.copy()
    bundle.scaled_context(ContextScaler.fit(bundle.context))
    assert np.allclose(bundle.context, original)


def test_an_empty_bundle_reports_zero_rather_than_dividing_by_zero() -> None:
    empty = TensorBundle(
        tokens=np.zeros((0, MAX_PLAYERS, tok.TOKEN_DIM), dtype=np.float32),
        mask=np.zeros((0, MAX_PLAYERS), dtype=bool),
        context=np.zeros((0, tok.CONTEXT_DIM), dtype=np.float32),
        labels=np.zeros(0, dtype=np.float32),
        match_id=np.array([]),
        aggregates=np.zeros((0, 4), dtype=np.float32),
    )
    assert len(empty) == 0
    assert empty.base_rate == 0.0
    assert empty.mean_players == 0.0


def test_max_players_covers_a_full_freeze_frame() -> None:
    """22 players is the whole pitch; `pad_player_arrays` raises above it rather
    than truncating, so this bound must not be set below reality."""
    assert MAX_PLAYERS >= 22
