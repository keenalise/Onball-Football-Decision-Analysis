"""Tests for the attention-interpretability analysis.

MODEL_RESEARCH.md §11.2.4 claims cross-attention weights answer "which defender
did the model consider". This module measures whether that holds for a fitted
model, so the measurement itself has to be correct: a sign error in the lane
correlation would turn a null result into a positive one.
"""

from __future__ import annotations

import numpy as np
import pytest

from beyond_the_result.evaluation import attention as att
from beyond_the_result.models.tokens import TOKEN_DIM, TOKEN_FIELDS


def _scene(
    n: int = 200,
    *,
    attend_to_lane: bool = True,
    n_players: int = 8,
    seed: int = 0,
) -> dict:
    """A synthetic set of decisions with a known attention policy.

    ``attend_to_lane=True`` builds a model that puts its weight on the opponents
    nearest the passing lane -- the interpretable outcome. False attends
    uniformly, which is the null.
    """
    rng = np.random.default_rng(seed)
    tokens = np.zeros((n, n_players, TOKEN_DIM))
    mask = np.ones((n, n_players), dtype=bool)
    lane = rng.uniform(0.0, 0.5, (n, n_players))
    tokens[:, :, TOKEN_FIELDS.index("dist_to_lane")] = lane
    tokens[:, :, TOKEN_FIELDS.index("dist_target")] = rng.uniform(0, 1, (n, n_players))
    # First two slots are teammates, the rest opponents; slot 0 is the actor.
    tokens[:, 2:, TOKEN_FIELDS.index("is_opponent")] = 1.0
    tokens[:, 0, TOKEN_FIELDS.index("is_actor")] = 1.0

    if attend_to_lane:
        logits = -lane * 20.0
        logits[:, :2] -= 5.0  # push weight away from teammates
    else:
        logits = np.zeros((n, n_players))
    weights = np.exp(logits)
    weights /= weights.sum(axis=1, keepdims=True)
    return {"weights": weights, "tokens": tokens, "mask": mask}


# --------------------------------------------------------------------------- #
# Token fields are resolved by name
# --------------------------------------------------------------------------- #


def test_token_indices_are_resolved_by_name() -> None:
    """Hard-coded indices would silently repoint if the token layout changed."""
    assert TOKEN_FIELDS[att.LANE_DISTANCE] == "dist_to_lane"
    assert TOKEN_FIELDS[att.IS_OPPONENT] == "is_opponent"
    assert TOKEN_FIELDS[att.IS_ACTOR] == "is_actor"
    assert TOKEN_FIELDS[att.TARGET_DISTANCE] == "dist_target"


# --------------------------------------------------------------------------- #
# The correlation sign -- a flip here would invert the finding
# --------------------------------------------------------------------------- #


def test_a_lane_focused_model_shows_negative_lane_correlation() -> None:
    """Attending to players *near* the lane means weight falls as distance
    rises, so the correlation must be negative."""
    report = att.analyse_attention(**_scene(attend_to_lane=True))
    assert report.lane_distance_correlation < -0.3


def test_a_uniform_model_reports_no_lane_correlation_at_all() -> None:
    """Uniform attention is a *constant* vector. With naive tie-breaking that
    becomes the sequence 0..n-1 and manufactures a correlation out of nothing,
    so the honest answer is NaN, not a number near zero."""
    report = att.analyse_attention(**_scene(attend_to_lane=False, seed=1))
    assert np.isnan(report.lane_distance_correlation)


def test_opponent_share_is_measured_not_assumed() -> None:
    focused = att.analyse_attention(**_scene(attend_to_lane=True, seed=2))
    uniform = att.analyse_attention(**_scene(attend_to_lane=False, seed=2))
    assert focused.mean_opponent_share > uniform.mean_opponent_share
    assert 0.0 <= uniform.mean_opponent_share <= 1.0


def test_the_nearest_lane_opponent_ranks_highly_for_a_focused_model() -> None:
    focused = att.analyse_attention(**_scene(attend_to_lane=True, seed=3))
    assert focused.mean_rank_of_nearest_lane_opponent == pytest.approx(1.0, abs=0.2)


def test_the_top_attended_player_is_an_opponent_for_a_focused_model() -> None:
    report = att.analyse_attention(**_scene(attend_to_lane=True, seed=4))
    assert report.top_is_opponent > 0.9


# --------------------------------------------------------------------------- #
# Peakedness
# --------------------------------------------------------------------------- #


def test_uniform_attention_has_peakedness_one() -> None:
    """1.0 means the model is not discriminating between players at all."""
    report = att.analyse_attention(**_scene(attend_to_lane=False, seed=5))
    assert report.mean_peakedness == pytest.approx(1.0, abs=0.05)


def test_focused_attention_is_peakier_than_uniform() -> None:
    focused = att.analyse_attention(**_scene(attend_to_lane=True, seed=6))
    assert focused.mean_peakedness > 1.5


# --------------------------------------------------------------------------- #
# Masking and edge cases
# --------------------------------------------------------------------------- #


def test_padded_slots_are_excluded() -> None:
    """A padded slot carries zero attention but must not be counted as a player,
    or the opponent share and peakedness are both wrong."""
    scene = _scene(n=50, n_players=10, seed=7)
    scene["mask"][:, 6:] = False
    scene["weights"][:, 6:] = 0.0
    scene["weights"] /= scene["weights"].sum(axis=1, keepdims=True)
    report = att.analyse_attention(**scene)
    assert report.n_decisions == 50
    assert np.isfinite(report.mean_peakedness)


def test_decisions_with_no_players_are_skipped_not_counted() -> None:
    scene = _scene(n=20, seed=8)
    scene["mask"][:5] = False
    report = att.analyse_attention(**scene)
    assert report.n_decisions == 15


def test_a_decision_with_no_opponents_contributes_no_rank() -> None:
    """Inventing a rank where there is no opponent would fabricate a number."""
    scene = _scene(n=10, seed=9)
    scene["tokens"][:, :, att.IS_OPPONENT] = 0.0
    report = att.analyse_attention(**scene)
    assert np.isnan(report.mean_rank_of_nearest_lane_opponent)


def test_subsampling_limits_the_rows_examined() -> None:
    report = att.analyse_attention(**_scene(n=200, seed=10), max_decisions=40)
    assert report.n_decisions == 40


def test_the_report_is_serialisable() -> None:
    d = att.analyse_attention(**_scene(seed=11)).as_dict()
    assert set(d) >= {
        "n_decisions",
        "mean_opponent_share",
        "lane_distance_correlation",
        "mean_peakedness",
    }


def test_spearman_handles_a_constant_input() -> None:
    """A constant carries no rank information; `argsort(argsort(...))` would
    return +1 here by breaking ties on position."""
    assert np.isnan(att._spearman(np.ones(10), np.arange(10.0)))


def test_average_ranks_share_ranks_between_ties() -> None:
    ranks = att._average_ranks(np.array([10.0, 20.0, 20.0, 30.0]))
    assert list(ranks) == [0.0, 1.5, 1.5, 3.0]


def test_average_ranks_of_a_constant_are_all_equal() -> None:
    assert len(set(att._average_ranks(np.ones(6)))) == 1


def test_spearman_is_unaffected_by_a_monotone_transform() -> None:
    """The property that makes it a *rank* correlation."""
    rng = np.random.default_rng(0)
    x = rng.normal(size=50)
    y = rng.normal(size=50)
    assert att._spearman(x, y) == pytest.approx(att._spearman(np.exp(x), y))


def test_spearman_matches_a_known_monotone_case() -> None:
    x = np.arange(10.0)
    assert att._spearman(x, x) == pytest.approx(1.0)
    assert att._spearman(x, -x) == pytest.approx(-1.0)
