"""The Franks et al. (2016) meta-metric battery -- the thesis's contribution.

`DQ` has no ground truth. Nobody can label a decision with its true quality, so
the metric cannot be validated by prediction accuracy against anything. What
*can* be established is whether it behaves like a measurement at all. Franks,
D'Amour, Cervone and Bornn (2016) set out three properties a sports metric must
have, and CONTEXT.md §13.2 adopts them as O5:

================= ================================================= ==============
Meta-metric       Procedure                                         Target
================= ================================================= ==============
**Discrimination** Split a player's actions at random into halves,   split-half
                   correlate the two estimates, repeat 20x           r >= 0.5
**Stability**      Correlate player `DQ` across halves of a          report; no
                   competition and across seasons                    threshold
**Independence**   Correlate `DQ` against VAEP, xT, G+A/90           low -- this is H2
================= ================================================= ==============

The three pull against each other, which is the point. A metric that is merely
*stable* might be measuring the player's position. One that *discriminates*
might be measuring volume. One that is *independent* of everything might be
measuring noise. Reporting all three together is what makes the claim falsifiable.

**Two guards against flattering ourselves.**

1. **Discrimination is split-half, so it understates the full-sample
   reliability.** The Spearman-Brown correction is reported alongside the raw
   correlation, because comparing an uncorrected split-half r against a
   published full-sample reliability would be comparing different quantities.

2. **Discrimination rises with sample size for any metric, including a random
   one.** A player with 400 actions will show a higher split-half correlation
   than one with 40 whatever is being measured. So the battery reports
   discrimination by minimum-actions threshold rather than at one cut-off, and
   alongside a **null**: the same computation with values reassigned *across*
   players, which breaks the player-value association while preserving both the
   pooled distribution and every player's action count.

   The null has to permute across players, not within them. Shuffling a
   player's own values changes nothing about how their two halves agree, so a
   within-player permutation reproduces the real score almost exactly -- an
   earlier version of this module did precisely that and reported a null of
   0.954 against a real value of 0.958, which would have made every genuine
   result look indistinguishable from noise.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

#: Minimum actions a player needs to enter the analysis. Franks et al. require a
#: volume threshold; too low and the correlation measures sampling noise.
DEFAULT_MIN_ACTIONS: int = 50

#: Thresholds at which discrimination is reported, so the reader can see how the
#: number moves with volume rather than being handed one cut-off.
DISCRIMINATION_THRESHOLDS: tuple[int, ...] = (20, 50, 100, 200)

#: Repetitions of the random split. Franks et al. use 20.
DEFAULT_REPEATS: int = 20


class InsufficientPlayersError(RuntimeError):
    """Too few players clear the volume threshold to correlate anything."""


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation with average ranks for ties.

    Shares the tie handling fixed in ``evaluation.attention``: the naive
    ``argsort(argsort(v))`` manufactures a correlation of +-1 from a constant
    vector, which would silently flatter a degenerate metric here.
    """
    if x.size < 3:
        return float("nan")
    rx = _average_ranks(np.asarray(x, dtype=np.float64))
    ry = _average_ranks(np.asarray(y, dtype=np.float64))
    rx = rx - rx.mean()
    ry = ry - ry.mean()
    denominator = np.sqrt((rx**2).sum() * (ry**2).sum())
    if denominator == 0:
        return float("nan")
    return float((rx * ry).sum() / denominator)


def _average_ranks(values: np.ndarray) -> np.ndarray:
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    sorted_values = values[order]
    start = 0
    for stop in range(1, len(sorted_values) + 1):
        if stop == len(sorted_values) or sorted_values[stop] != sorted_values[start]:
            if stop - start > 1:
                ranks[order[start:stop]] = ranks[order[start:stop]].mean()
            start = stop
    return ranks


def spearman_brown(split_half: float, parts: int = 2) -> float:
    """Correct a split-half correlation to full-sample reliability.

    ``r_full = k*r / (1 + (k-1)*r)``. Reported *alongside* the raw split-half
    value, never instead of it.
    """
    if not np.isfinite(split_half) or split_half <= -1.0:
        return float("nan")
    return float(parts * split_half / (1 + (parts - 1) * split_half))


@dataclass(frozen=True)
class DiscriminationResult:
    """Split-half reliability at one volume threshold."""

    min_actions: int
    n_players: int
    mean_correlation: float
    std_correlation: float
    spearman_brown: float
    #: The same computation with values shuffled within each player: the null.
    shuffled_mean: float

    @property
    def meets_target(self) -> bool:
        """CONTEXT.md §13.2 sets r >= 0.5 as the target."""
        return bool(np.isfinite(self.mean_correlation) and self.mean_correlation >= 0.5)

    @property
    def exceeds_null(self) -> bool:
        return bool(
            np.isfinite(self.mean_correlation)
            and np.isfinite(self.shuffled_mean)
            and self.mean_correlation > self.shuffled_mean + 2 * self.std_correlation
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "min_actions": self.min_actions,
            "n_players": self.n_players,
            "mean_correlation": round(self.mean_correlation, 6),
            "std_correlation": round(self.std_correlation, 6),
            "spearman_brown": round(self.spearman_brown, 6),
            "shuffled_mean": round(self.shuffled_mean, 6),
            "meets_target_0_5": self.meets_target,
            "exceeds_null": self.exceeds_null,
        }


def discrimination(
    values: np.ndarray,
    players: np.ndarray,
    *,
    min_actions: int = DEFAULT_MIN_ACTIONS,
    repeats: int = DEFAULT_REPEATS,
    seed: int = 42,
    shuffled: bool = True,
) -> DiscriminationResult:
    """Split-half reliability of a per-action metric aggregated by player.

    Each player's actions are split at random into halves, each half averaged,
    and the two vectors correlated across players; repeated ``repeats`` times.

    Args:
        values: Per-action metric values.
        players: Per-action player identifier.
        min_actions: Volume threshold for inclusion.
        repeats: Random splits to average over.
        seed: Reproducibility.
        shuffled: Also compute the null (values permuted within each player).
    """
    value_array = np.asarray(values, dtype=np.float64).ravel()
    player_array = np.asarray(players).ravel()
    if value_array.size != player_array.size:
        raise ValueError(
            f"values has {value_array.size} entries for {player_array.size} players"
        )

    grouped = {
        p: value_array[player_array == p]
        for p in np.unique(player_array)
    }
    eligible = {p: v for p, v in grouped.items() if len(v) >= min_actions}
    if len(eligible) < 3:
        raise InsufficientPlayersError(
            f"only {len(eligible)} players have >= {min_actions} actions; "
            "need at least 3 to correlate"
        )

    rng = np.random.default_rng(seed)
    correlations = [_one_split(eligible, rng) for _ in range(repeats)]
    finite = np.array([c for c in correlations if np.isfinite(c)])

    null_mean = float("nan")
    if shuffled:
        null_rng = np.random.default_rng(seed + 1)
        nulls = np.array(
            [
                _one_split(_permute_across_players(eligible, null_rng), null_rng)
                for _ in range(repeats)
            ],
            dtype=float,
        )
        nulls = nulls[np.isfinite(nulls)]
        null_mean = float(nulls.mean()) if nulls.size else float("nan")

    mean_correlation = float(finite.mean()) if finite.size else float("nan")
    return DiscriminationResult(
        min_actions=min_actions,
        n_players=len(eligible),
        mean_correlation=mean_correlation,
        std_correlation=float(finite.std()) if finite.size else float("nan"),
        spearman_brown=spearman_brown(mean_correlation),
        shuffled_mean=null_mean,
    )


def _permute_across_players(
    grouped: dict[Any, np.ndarray], rng: np.random.Generator
) -> dict[Any, np.ndarray]:
    """Redistribute all values across players, keeping each player's count.

    This is the null discrimination is compared against. It must break the link
    between *player* and *value*; permuting a player's own values does not,
    because split-half agreement depends only on the within-player distribution,
    which a within-player shuffle leaves untouched.
    """
    pooled = np.concatenate([v for v in grouped.values()]) if grouped else np.zeros(0)
    shuffled = rng.permutation(pooled)
    out: dict[Any, np.ndarray] = {}
    cursor = 0
    for player, values in grouped.items():
        out[player] = shuffled[cursor : cursor + len(values)]
        cursor += len(values)
    return out


def _one_split(grouped: dict[Any, np.ndarray], rng: np.random.Generator) -> float:
    """One random split-half correlation across players."""
    first: list[float] = []
    second: list[float] = []
    for v in grouped.values():
        order = rng.permutation(len(v))
        half = len(v) // 2
        if half == 0:
            continue
        first.append(float(v[order[:half]].mean()))
        second.append(float(v[order[half : 2 * half]].mean()))
    if len(first) < 3:
        return float("nan")
    return _spearman(np.array(first), np.array(second))


def discrimination_curve(
    values: np.ndarray,
    players: np.ndarray,
    *,
    thresholds: tuple[int, ...] = DISCRIMINATION_THRESHOLDS,
    repeats: int = DEFAULT_REPEATS,
    seed: int = 42,
) -> list[DiscriminationResult]:
    """Discrimination at several volume thresholds.

    Split-half reliability rises with sample size for *any* metric, so a single
    threshold invites reading volume as quality. Reporting the curve makes that
    visible instead.
    """
    out = []
    for threshold in thresholds:
        try:
            out.append(
                discrimination(
                    values, players, min_actions=threshold, repeats=repeats, seed=seed
                )
            )
        except InsufficientPlayersError:
            continue
    return out


@dataclass(frozen=True)
class StabilityResult:
    """Correlation of a player-level metric between two disjoint periods."""

    label: str
    n_players: int
    correlation: float
    first_period_actions: int
    second_period_actions: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "n_players": self.n_players,
            "correlation": round(self.correlation, 6),
            "first_period_actions": self.first_period_actions,
            "second_period_actions": self.second_period_actions,
        }


def stability(
    frame: pd.DataFrame,
    *,
    value_column: str = "dq",
    player_column: str = "player",
    period_column: str = "period",
    min_actions: int = DEFAULT_MIN_ACTIONS,
    label: str = "within-competition",
) -> StabilityResult:
    """Correlate player means between two periods.

    Unlike discrimination, the split here is **not** random: it is temporal, so
    a real change in a player's decision-making shows up as instability rather
    than being averaged away. CONTEXT.md §13.2 deliberately pre-asserts no
    threshold -- a metric that is perfectly stable may simply be measuring
    position rather than decisions.
    """
    periods = sorted(frame[period_column].dropna().unique())
    if len(periods) < 2:
        raise InsufficientPlayersError(
            f"need two periods in {period_column!r}, found {len(periods)}"
        )
    first = frame[frame[period_column] == periods[0]]
    second = frame[frame[period_column] == periods[1]]

    first_means = first.groupby(player_column)[value_column].agg(["mean", "size"])
    second_means = second.groupby(player_column)[value_column].agg(["mean", "size"])
    joined = first_means.join(second_means, lsuffix="_a", rsuffix="_b", how="inner")
    joined = joined[(joined["size_a"] >= min_actions) & (joined["size_b"] >= min_actions)]
    if len(joined) < 3:
        raise InsufficientPlayersError(
            f"only {len(joined)} players clear {min_actions} actions in both periods"
        )

    return StabilityResult(
        label=label,
        n_players=len(joined),
        correlation=_spearman(
            joined["mean_a"].to_numpy(), joined["mean_b"].to_numpy()
        ),
        first_period_actions=int(joined["size_a"].sum()),
        second_period_actions=int(joined["size_b"].sum()),
    )


@dataclass(frozen=True)
class IndependenceResult:
    """Correlation of `DQ` against an existing metric, at player level."""

    against: str
    n_players: int
    correlation: float

    @property
    def is_independent(self) -> bool:
        """H2 predicts a low correlation. |r| < 0.5 is the reading used here."""
        return bool(np.isfinite(self.correlation) and abs(self.correlation) < 0.5)

    def as_dict(self) -> dict[str, Any]:
        return {
            "against": self.against,
            "n_players": self.n_players,
            "correlation": round(self.correlation, 6),
            "independent_below_0_5": self.is_independent,
        }


def independence(
    frame: pd.DataFrame,
    *,
    value_column: str = "dq",
    against: tuple[str, ...] = (),
    player_column: str = "player",
    min_actions: int = DEFAULT_MIN_ACTIONS,
) -> list[IndependenceResult]:
    """Correlate player-mean `DQ` against player-mean comparison metrics.

    This is **H2**: if `DQ` merely reproduced xT or VAEP it would be a
    reparametrisation of existing work rather than a new measurement. A high
    correlation is therefore a *negative* result for the thesis, and reporting it
    honestly is the whole point of including the test.
    """
    aggregated = frame.groupby(player_column).agg(
        **{
            "value": (value_column, "mean"),
            "n": (value_column, "size"),
            **{name: (name, "mean") for name in against if name in frame},
        }
    )
    aggregated = aggregated[aggregated["n"] >= min_actions]
    if len(aggregated) < 3:
        raise InsufficientPlayersError(
            f"only {len(aggregated)} players clear {min_actions} actions"
        )
    out = []
    for name in against:
        if name not in aggregated:
            continue
        out.append(
            IndependenceResult(
                against=name,
                n_players=len(aggregated),
                correlation=_spearman(
                    aggregated["value"].to_numpy(), aggregated[name].to_numpy()
                ),
            )
        )
    return out


@dataclass
class MetaMetricReport:
    """The full battery for one metric on one split."""

    metric: str
    split: str
    discrimination: list[DiscriminationResult] = field(default_factory=list)
    stability: list[StabilityResult] = field(default_factory=list)
    independence: list[IndependenceResult] = field(default_factory=list)
    notes: list[str] = field(default_factory=list)

    def headline_discrimination(self) -> DiscriminationResult | None:
        """The result at :data:`DEFAULT_MIN_ACTIONS`, for one-line reporting."""
        for result in self.discrimination:
            if result.min_actions == DEFAULT_MIN_ACTIONS:
                return result
        return self.discrimination[0] if self.discrimination else None

    def verdict(self) -> str:
        """A plain-language summary that does not overclaim."""
        headline = self.headline_discrimination()
        if headline is None:
            return "discrimination could not be computed"
        parts = [
            f"discrimination r={headline.mean_correlation:.3f} "
            f"({'meets' if headline.meets_target else 'below'} the 0.5 target)"
        ]
        if not headline.exceeds_null:
            parts.append("does NOT clearly exceed the shuffled null")
        dependent = [r.against for r in self.independence if not r.is_independent]
        if dependent:
            parts.append(f"not independent of {', '.join(dependent)}")
        return "; ".join(parts)

    def as_dict(self) -> dict[str, Any]:
        return {
            "metric": self.metric,
            "split": self.split,
            "verdict": self.verdict(),
            "discrimination": [d.as_dict() for d in self.discrimination],
            "stability": [s.as_dict() for s in self.stability],
            "independence": [i.as_dict() for i in self.independence],
            "notes": self.notes,
        }
