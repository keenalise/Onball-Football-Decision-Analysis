"""Does the VCSE actually look at the players that matter?

MODEL_RESEARCH.md §11.2.4 lists interpretability as one of six justifications for
the architecture: cross-attention weights are supposed to answer "which defender
did the model consider for this pass". That is a claim about the fitted model,
not a property of attention in general, so it is measured here rather than
asserted.

The test is deliberately simple and falsifiable. For each decision, take the
attention the candidate query places on each visible player and ask where the
mass went:

- **Share on opponents.** A pass-success model that attends mostly to teammates
  is not reasoning about who might intercept.
- **Correlation with lane distance.** The defender who matters for a pass is the
  one near the line the ball travels along. If attention is interpretable at
  all, it should be *negatively* correlated with distance to that lane.
- **Rank of the nearest-to-lane opponent.** Where does the geometrically obvious
  player sit in the model's own ordering?

A null result here is reportable and does not invalidate the model: attention
weights are, as §8.4 records, *suggestive rather than causal*. What would be
dishonest is presenting an attention heat map as an explanation without ever
checking that it tracks the geometry.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from beyond_the_result.models.tokens import TOKEN_FIELDS

#: Token dimensions this analysis reads, resolved by name so a change to the
#: token layout cannot silently repoint them at the wrong column.
LANE_DISTANCE = TOKEN_FIELDS.index("dist_to_lane")
IS_OPPONENT = TOKEN_FIELDS.index("is_opponent")
IS_ACTOR = TOKEN_FIELDS.index("is_actor")
TARGET_DISTANCE = TOKEN_FIELDS.index("dist_target")


@dataclass(frozen=True)
class AttentionReport:
    """Where a fitted model's attention went, aggregated over decisions."""

    n_decisions: int
    mean_opponent_share: float
    mean_actor_share: float
    #: Spearman correlation between attention weight and distance to the passing
    #: lane, over opponents. Negative means the model attends to players near the
    #: lane, which is the interpretable outcome.
    lane_distance_correlation: float
    #: Same, for distance to the candidate's target.
    target_distance_correlation: float
    #: Share of decisions whose top-attended player is an opponent.
    top_is_opponent: float
    #: Mean attention rank of the opponent closest to the lane, where 1 is the
    #: most-attended player of all.
    mean_rank_of_nearest_lane_opponent: float
    #: Uniform attention would be 1/n; this is the mean ratio of the maximum
    #: weight to that, so 1.0 means the model is not discriminating at all.
    mean_peakedness: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_decisions": self.n_decisions,
            "mean_opponent_share": round(self.mean_opponent_share, 6),
            "mean_actor_share": round(self.mean_actor_share, 6),
            "lane_distance_correlation": round(self.lane_distance_correlation, 6),
            "target_distance_correlation": round(self.target_distance_correlation, 6),
            "top_is_opponent": round(self.top_is_opponent, 6),
            "mean_rank_of_nearest_lane_opponent": round(
                self.mean_rank_of_nearest_lane_opponent, 6
            ),
            "mean_peakedness": round(self.mean_peakedness, 6),
        }


def _average_ranks(values: np.ndarray) -> np.ndarray:
    """Ranks with ties resolved to their mean, as Spearman's definition requires.

    The naive ``argsort(argsort(v))`` breaks ties by position instead, which
    turns a *constant* vector into the sequence 0..n-1 and so manufactures a
    correlation of +-1 out of nothing. That matters here: uniform attention is
    exactly a constant vector, and it is the null this analysis must be able to
    report.
    """
    order = np.argsort(values, kind="stable")
    ranks = np.empty(len(values), dtype=np.float64)
    ranks[order] = np.arange(len(values), dtype=np.float64)
    sorted_values = values[order]
    # Average the ranks within each run of equal values.
    start = 0
    for stop in range(1, len(sorted_values) + 1):
        if stop == len(sorted_values) or sorted_values[stop] != sorted_values[start]:
            if stop - start > 1:
                ranks[order[start:stop]] = ranks[order[start:stop]].mean()
            start = stop
    return ranks


def _spearman(x: np.ndarray, y: np.ndarray) -> float:
    """Rank correlation, computed without pulling in scipy for one function.

    Returns NaN when either input is constant: there is no rank information in a
    constant, and any number returned would be an artefact of tie-breaking.
    """
    if x.size < 3:
        return float("nan")
    rx = _average_ranks(np.asarray(x, dtype=np.float64))
    ry = _average_ranks(np.asarray(y, dtype=np.float64))
    rx -= rx.mean()
    ry -= ry.mean()
    denominator = np.sqrt((rx**2).sum() * (ry**2).sum())
    if denominator == 0:
        return float("nan")
    return float((rx * ry).sum() / denominator)


def analyse_attention(
    *,
    weights: np.ndarray,
    tokens: np.ndarray,
    mask: np.ndarray,
    max_decisions: int | None = None,
) -> AttentionReport:
    """Summarise cross-attention weights against the token geometry.

    Args:
        weights: ``(n, max_players)`` attention from the candidate query.
        tokens: ``(n, max_players, TOKEN_DIM)`` the tokens attended over.
        mask: ``(n, max_players)`` True where a real player sits.
        max_decisions: Subsample for speed; None uses everything.
    """
    weights = np.asarray(weights, dtype=np.float64)
    tokens = np.asarray(tokens, dtype=np.float64)
    mask = np.asarray(mask, dtype=bool)
    if max_decisions is not None and len(weights) > max_decisions:
        weights = weights[:max_decisions]
        tokens = tokens[:max_decisions]
        mask = mask[:max_decisions]

    opponent = (tokens[:, :, IS_OPPONENT] > 0.5) & mask
    actor = (tokens[:, :, IS_ACTOR] > 0.5) & mask
    counts = mask.sum(axis=1)
    usable = counts > 0

    total = np.where(usable, weights.sum(axis=1), 1.0)
    opponent_share = (weights * opponent).sum(axis=1) / total
    actor_share = (weights * actor).sum(axis=1) / total

    # Peakedness: maximum weight relative to what uniform attention would give.
    peak = np.where(usable, weights.max(axis=1), 0.0)
    peakedness = peak * np.where(counts > 0, counts, 1)

    # Pool opponents across decisions for the correlations. Attention is
    # normalised per decision, so comparing raw weights across decisions of
    # different sizes would conflate cardinality with emphasis; the weight is
    # therefore scaled by the decision's player count first.
    scaled = weights * np.where(counts > 0, counts, 1)[:, np.newaxis]
    pooled_weight = scaled[opponent]
    pooled_lane = tokens[:, :, LANE_DISTANCE][opponent]
    pooled_target = tokens[:, :, TARGET_DISTANCE][opponent]

    top_index = np.argmax(np.where(mask, weights, -np.inf), axis=1)
    rows = np.arange(len(weights))
    top_is_opponent = opponent[rows, top_index][usable]

    ranks = _nearest_lane_opponent_rank(weights, tokens, mask, opponent)

    return AttentionReport(
        n_decisions=int(usable.sum()),
        mean_opponent_share=float(opponent_share[usable].mean()),
        mean_actor_share=float(actor_share[usable].mean()),
        lane_distance_correlation=_spearman(pooled_weight, pooled_lane),
        target_distance_correlation=_spearman(pooled_weight, pooled_target),
        top_is_opponent=float(top_is_opponent.mean()) if top_is_opponent.size else float("nan"),
        mean_rank_of_nearest_lane_opponent=(
            float(np.nanmean(ranks)) if ranks.size else float("nan")
        ),
        mean_peakedness=float(peakedness[usable].mean()),
    )


def _nearest_lane_opponent_rank(
    weights: np.ndarray, tokens: np.ndarray, mask: np.ndarray, opponent: np.ndarray
) -> np.ndarray:
    """Attention rank of the opponent closest to the passing lane, 1 = highest.

    Decisions with no visible opponent contribute NaN rather than a fabricated
    rank.
    """
    lane = np.where(opponent, tokens[:, :, LANE_DISTANCE], np.inf)
    has_opponent = np.isfinite(lane).any(axis=1)
    nearest = np.argmin(lane, axis=1)

    # Rank by descending attention among real players only.
    attention = np.where(mask, weights, -np.inf)
    order = np.argsort(-attention, axis=1)
    rank_of_slot = np.empty_like(order)
    np.put_along_axis(
        rank_of_slot, order, np.broadcast_to(np.arange(order.shape[1]), order.shape), axis=1
    )
    rows = np.arange(len(weights))
    ranks = rank_of_slot[rows, nearest].astype(float) + 1.0
    return ranks[has_opponent]
