"""Tests for the Franks et al. (2016) meta-metric battery.

The battery is the thesis's contribution, so its *measurement* has to be
trustworthy before any verdict it produces is believed. Three properties are
tested hardest, each because getting it wrong would flatter the metric:

1. **A pure-noise metric must not pass discrimination.** If random values score
   well, the test proves nothing about `DQ`.
2. **The shuffled null must rise with the real score when volume drives both.**
   Split-half reliability increases with sample size for any metric, so the null
   is what separates signal from volume.
3. **Ties must not manufacture correlation.** A constant metric has no rank
   information; the naive `argsort(argsort(...))` would return +1.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.evaluation import meta_metrics as meta


def _player_values(
    n_players: int = 40,
    actions: int = 80,
    *,
    signal: float = 1.0,
    noise: float = 1.0,
    seed: int = 0,
) -> tuple[np.ndarray, np.ndarray]:
    """Per-action values with a tunable player-level signal.

    ``signal=0`` makes every player identical in expectation, so any
    discrimination found is an artefact.
    """
    rng = np.random.default_rng(seed)
    skill = rng.normal(0, signal, n_players)
    values = []
    players = []
    for i in range(n_players):
        values.append(rng.normal(skill[i], noise, actions))
        players.extend([f"p{i}"] * actions)
    return np.concatenate(values), np.array(players)


# --------------------------------------------------------------------------- #
# Rank correlation
# --------------------------------------------------------------------------- #


def test_spearman_handles_ties_without_inventing_correlation() -> None:
    assert np.isnan(meta._spearman(np.ones(10), np.arange(10.0)))


def test_spearman_recovers_a_monotone_relationship() -> None:
    x = np.arange(20.0)
    assert meta._spearman(x, x) == pytest.approx(1.0)
    assert meta._spearman(x, -x) == pytest.approx(-1.0)


def test_average_ranks_share_ranks_between_ties() -> None:
    assert list(meta._average_ranks(np.array([1.0, 2.0, 2.0, 3.0]))) == [0.0, 1.5, 1.5, 3.0]


# --------------------------------------------------------------------------- #
# Spearman-Brown
# --------------------------------------------------------------------------- #


def test_spearman_brown_corrects_upward() -> None:
    """Split-half understates full-sample reliability, so the correction raises
    it -- and must be reported alongside the raw value, never instead of it."""
    assert meta.spearman_brown(0.5) == pytest.approx(2 / 3)
    assert meta.spearman_brown(0.5) > 0.5


def test_spearman_brown_of_zero_is_zero_and_of_one_is_one() -> None:
    assert meta.spearman_brown(0.0) == pytest.approx(0.0)
    assert meta.spearman_brown(1.0) == pytest.approx(1.0)


def test_spearman_brown_of_a_nan_stays_nan() -> None:
    assert np.isnan(meta.spearman_brown(float("nan")))


# --------------------------------------------------------------------------- #
# Discrimination
# --------------------------------------------------------------------------- #


def test_a_real_player_signal_is_discriminated() -> None:
    values, players = _player_values(signal=1.0, noise=1.0, seed=1)
    result = meta.discrimination(values, players, min_actions=50, repeats=10)
    assert result.mean_correlation > 0.5
    assert result.meets_target
    assert result.exceeds_null


def test_a_pure_noise_metric_does_not_discriminate() -> None:
    """The control that makes a positive result meaningful."""
    values, players = _player_values(signal=0.0, noise=1.0, seed=2)
    result = meta.discrimination(values, players, min_actions=50, repeats=10)
    assert abs(result.mean_correlation) < 0.3
    assert not result.meets_target


def test_the_null_permutes_across_players_not_within_them() -> None:
    """The null must break the player-value link. A within-player shuffle does
    not: split-half agreement depends only on a player's own distribution, which
    such a shuffle leaves untouched. An earlier version did exactly that and
    produced a null of 0.954 against a real value of 0.958."""
    values, players = _player_values(signal=1.5, noise=1.0, seed=3)
    result = meta.discrimination(values, players, min_actions=50, repeats=10)
    assert result.mean_correlation > 0.7
    assert abs(result.shuffled_mean) < 0.3, (
        f"null {result.shuffled_mean:.3f} is not a null"
    )
    assert result.exceeds_null


def test_the_null_preserves_each_player_action_count() -> None:
    rng = np.random.default_rng(0)
    grouped = {"a": np.arange(10.0), "b": np.arange(5.0), "c": np.arange(20.0)}
    permuted = meta._permute_across_players(grouped, rng)
    assert {k: len(v) for k, v in permuted.items()} == {"a": 10, "b": 5, "c": 20}
    # The pooled multiset is unchanged -- only who holds which value.
    assert sorted(np.concatenate(list(permuted.values()))) == sorted(
        np.concatenate(list(grouped.values()))
    )


def test_discrimination_reports_the_player_count_it_used() -> None:
    values, players = _player_values(n_players=30, actions=60, seed=4)
    result = meta.discrimination(values, players, min_actions=50, repeats=5)
    assert result.n_players == 30


def test_a_threshold_no_player_clears_raises_rather_than_reporting_zero() -> None:
    values, players = _player_values(n_players=30, actions=60, seed=4)
    with pytest.raises(meta.InsufficientPlayersError):
        meta.discrimination(values, players, min_actions=70, repeats=5)


def test_too_few_eligible_players_raises_rather_than_returning_a_number() -> None:
    values, players = _player_values(n_players=2, actions=60, seed=5)
    with pytest.raises(meta.InsufficientPlayersError):
        meta.discrimination(values, players, min_actions=50)


def test_mismatched_lengths_raise() -> None:
    with pytest.raises(ValueError, match="values has"):
        meta.discrimination(np.zeros(10), np.array(["a"] * 5))


def test_the_curve_reports_several_thresholds() -> None:
    """One cut-off invites reading volume as quality."""
    values, players = _player_values(n_players=60, actions=250, seed=6)
    curve = meta.discrimination_curve(values, players, thresholds=(20, 50, 100), repeats=5)
    assert [r.min_actions for r in curve] == [20, 50, 100]
    assert all(r.n_players > 0 for r in curve)


def test_the_curve_skips_thresholds_no_player_clears() -> None:
    values, players = _player_values(n_players=10, actions=30, seed=7)
    curve = meta.discrimination_curve(values, players, thresholds=(20, 500), repeats=3)
    assert [r.min_actions for r in curve] == [20]


def test_discrimination_is_reproducible_for_a_fixed_seed() -> None:
    values, players = _player_values(seed=8)
    a = meta.discrimination(values, players, min_actions=50, repeats=5, seed=11)
    b = meta.discrimination(values, players, min_actions=50, repeats=5, seed=11)
    assert a.mean_correlation == pytest.approx(b.mean_correlation)


# --------------------------------------------------------------------------- #
# Stability
# --------------------------------------------------------------------------- #


def _two_period_frame(correlated: bool = True, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(30):
        skill_a = rng.normal(0, 1)
        skill_b = skill_a if correlated else rng.normal(0, 1)
        for period, skill in (("first", skill_a), ("second", skill_b)):
            for value in rng.normal(skill, 0.5, 60):
                rows.append({"player": f"p{i}", "period": period, "dq": value})
    return pd.DataFrame(rows)


def test_a_player_who_stays_the_same_is_stable() -> None:
    result = meta.stability(_two_period_frame(correlated=True, seed=1), min_actions=50)
    assert result.correlation > 0.7
    assert result.n_players == 30


def test_a_player_who_changes_is_not_stable() -> None:
    result = meta.stability(_two_period_frame(correlated=False, seed=2), min_actions=50)
    assert abs(result.correlation) < 0.4


def test_stability_needs_two_periods() -> None:
    frame = pd.DataFrame({"player": ["a"] * 60, "period": ["only"] * 60, "dq": 1.0})
    with pytest.raises(meta.InsufficientPlayersError, match="two periods"):
        meta.stability(frame)


def test_stability_requires_the_volume_threshold_in_both_periods() -> None:
    frame = _two_period_frame(seed=3)
    with pytest.raises(meta.InsufficientPlayersError):
        meta.stability(frame, min_actions=10_000)


# --------------------------------------------------------------------------- #
# Independence -- this is H2
# --------------------------------------------------------------------------- #


def _independence_frame(coupling: float, seed: int = 0) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(40):
        base = rng.normal(0, 1)
        for _ in range(60):
            dq = rng.normal(base, 0.4)
            rows.append(
                {
                    "player": f"p{i}",
                    "dq": dq,
                    "xt_added": coupling * base + (1 - coupling) * rng.normal(0, 1),
                }
            )
    return pd.DataFrame(rows)


def test_a_metric_that_restates_xt_is_flagged_as_not_independent() -> None:
    """A high correlation is a *negative* result for the thesis, and the test
    exists to surface it rather than hide it."""
    results = meta.independence(
        _independence_frame(coupling=1.0, seed=1), against=("xt_added",), min_actions=50
    )
    assert len(results) == 1
    assert abs(results[0].correlation) > 0.8
    assert not results[0].is_independent


def test_a_genuinely_different_metric_is_independent() -> None:
    results = meta.independence(
        _independence_frame(coupling=0.0, seed=2), against=("xt_added",), min_actions=50
    )
    assert results[0].is_independent


def test_absent_comparison_columns_are_skipped_not_invented() -> None:
    results = meta.independence(
        _independence_frame(coupling=0.5, seed=3),
        against=("xt_added", "vaep_not_built_yet"),
        min_actions=50,
    )
    assert [r.against for r in results] == ["xt_added"]


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def test_the_verdict_states_a_failure_plainly() -> None:
    values, players = _player_values(signal=0.0, seed=9)
    report = meta.MetaMetricReport(
        metric="dq",
        split="test",
        discrimination=[meta.discrimination(values, players, min_actions=50, repeats=5)],
    )
    verdict = report.verdict()
    assert "below the 0.5 target" in verdict


def test_the_verdict_names_metrics_dq_is_not_independent_of() -> None:
    report = meta.MetaMetricReport(
        metric="dq",
        split="test",
        discrimination=[
            meta.discrimination(*_player_values(signal=1.0, seed=10), min_actions=50, repeats=5)
        ],
        independence=[meta.IndependenceResult(against="xt_added", n_players=40, correlation=0.9)],
    )
    assert "not independent of xt_added" in report.verdict()


def test_a_report_with_no_discrimination_says_so_rather_than_passing() -> None:
    report = meta.MetaMetricReport(metric="dq", split="test")
    assert "could not be computed" in report.verdict()
    assert report.headline_discrimination() is None


def test_the_report_is_serialisable() -> None:
    values, players = _player_values(seed=12)
    report = meta.MetaMetricReport(
        metric="dq",
        split="test",
        discrimination=meta.discrimination_curve(values, players, thresholds=(50,), repeats=3),
    )
    d = report.as_dict()
    assert d["metric"] == "dq"
    assert "verdict" in d
    assert len(d["discrimination"]) == 1
