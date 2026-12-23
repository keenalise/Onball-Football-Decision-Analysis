"""Tests for candidate-relative player tokenisation.

Two properties matter more than the rest and are tested hardest:

1. **The lane geometry is correct**, because `dist_to_lane` is the single token
   dimension carrying the geometry a passing decision turns on.
2. **The four freeze-frame aggregates are withheld**, because handing a set
   encoder the aggregation it is meant to replace would make the whole of
   experiment E2 vacuous.
"""

from __future__ import annotations

import numpy as np
import pytest

from beyond_the_result.features import geometry as geo
from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models import tokens as tok


def _players(
    xy: list[tuple[float, float]],
    teammate: list[bool] | None = None,
    actor: list[bool] | None = None,
    keeper: list[bool] | None = None,
) -> dict:
    n = len(xy)
    return {
        "player_x": np.array([p[0] for p in xy], dtype=float),
        "player_y": np.array([p[1] for p in xy], dtype=float),
        "player_teammate": np.array(teammate if teammate is not None else [False] * n),
        "player_actor": np.array(actor if actor is not None else [False] * n),
        "player_keeper": np.array(keeper if keeper is not None else [False] * n),
    }


def _field(matrix: np.ndarray, name: str) -> np.ndarray:
    return matrix[:, tok.TOKEN_FIELDS.index(name)]


# --------------------------------------------------------------------------- #
# The experimental contract
# --------------------------------------------------------------------------- #


def test_the_four_freeze_frame_aggregates_are_withheld() -> None:
    """Experiment E2 asks whether the set beats the summary. Giving the model
    the summary would answer nothing."""
    for name in tok.AGGREGATE_COLUMNS:
        assert name in FEATURE_COLUMNS, f"{name} must exist to be withheld"
        assert name not in tok.CONTEXT_COLUMNS


def test_context_is_the_gbm_feature_set_minus_exactly_those_four() -> None:
    assert set(tok.CONTEXT_COLUMNS) | set(tok.AGGREGATE_COLUMNS) == set(FEATURE_COLUMNS)
    assert len(tok.CONTEXT_COLUMNS) == len(FEATURE_COLUMNS) - 4


def test_visibility_counts_are_kept_in_context() -> None:
    """They describe how much was seen, not where anyone stood."""
    for name in ("has_frame", "n_visible_opponents", "n_visible_teammates", "target_visible"):
        assert name in tok.CONTEXT_COLUMNS


def test_context_vector_follows_the_declared_order() -> None:
    row = {c: float(i) for i, c in enumerate(tok.CONTEXT_COLUMNS)}
    vector = tok.context_vector(row)
    assert vector.shape == (tok.CONTEXT_DIM,)
    assert np.allclose(vector, np.arange(tok.CONTEXT_DIM))


# --------------------------------------------------------------------------- #
# Lane geometry
# --------------------------------------------------------------------------- #


def test_a_player_on_the_lane_has_zero_lane_distance() -> None:
    m = tok.tokenise(**_players([(50.0, 40.0)]), origin=(20.0, 40.0), target=(80.0, 40.0))
    assert _field(m, "dist_to_lane")[0] == pytest.approx(0.0, abs=1e-6)
    assert _field(m, "along_lane")[0] == pytest.approx(0.5)


def test_lane_distance_is_perpendicular_not_euclidean() -> None:
    """A player 10m to the side of the midpoint is 10m from the lane, not 30m
    from the origin."""
    m = tok.tokenise(
        **_players([(50.0, 50.0)]),
        origin=(20.0, 40.0),
        target=(80.0, 40.0),
        config=tok.TokenConfig(normalise=False),
    )
    assert _field(m, "dist_to_lane")[0] == pytest.approx(10.0)
    assert _field(m, "dist_origin")[0] == pytest.approx(np.hypot(30.0, 10.0))


def test_a_player_behind_the_origin_clamps_to_the_segment_end() -> None:
    """Distance is to the segment, not the infinite line: a defender 20m behind
    the passer is not 'in the lane'."""
    m = tok.tokenise(
        **_players([(0.0, 40.0)]),
        origin=(20.0, 40.0),
        target=(80.0, 40.0),
        config=tok.TokenConfig(normalise=False),
    )
    assert _field(m, "along_lane")[0] == pytest.approx(0.0)
    assert _field(m, "dist_to_lane")[0] == pytest.approx(20.0)


def test_a_player_beyond_the_target_clamps_to_one() -> None:
    m = tok.tokenise(
        **_players([(100.0, 40.0)]),
        origin=(20.0, 40.0),
        target=(80.0, 40.0),
        config=tok.TokenConfig(normalise=False),
    )
    assert _field(m, "along_lane")[0] == pytest.approx(1.0)
    assert _field(m, "dist_to_lane")[0] == pytest.approx(20.0)


def test_a_degenerate_lane_falls_back_to_distance_from_origin() -> None:
    """A retain candidate has origin == target and therefore no direction."""
    m = tok.tokenise(
        **_players([(30.0, 50.0)]),
        origin=(20.0, 40.0),
        target=(20.0, 40.0),
        config=tok.TokenConfig(normalise=False),
    )
    assert _field(m, "dist_to_lane")[0] == pytest.approx(np.hypot(10.0, 10.0))
    assert _field(m, "along_lane")[0] == pytest.approx(0.0)
    assert np.all(np.isfinite(m))


def test_lane_distance_agrees_with_the_geometry_module() -> None:
    """The tokeniser vectorises what `geometry.point_to_segment_distance` does
    one point at a time; the two must not drift apart."""
    rng = np.random.default_rng(7)
    pts = rng.uniform([0, 0], [120, 80], size=(20, 2))  # under the 22-player cap
    origin, target = (15.0, 22.0), (97.0, 61.0)
    m = tok.tokenise(
        **_players([(float(x), float(y)) for x, y in pts]),
        origin=origin,
        target=target,
        config=tok.TokenConfig(normalise=False),
    )
    expected = [
        geo.point_to_segment_distance((float(x), float(y)), origin, target) for x, y in pts
    ]
    assert np.allclose(_field(m, "dist_to_lane"), expected, atol=1e-6)


# --------------------------------------------------------------------------- #
# Role flags
# --------------------------------------------------------------------------- #


def test_role_flags_are_mutually_consistent() -> None:
    m = tok.tokenise(
        **_players(
            [(10.0, 40.0), (50.0, 30.0), (110.0, 40.0)],
            teammate=[True, False, False],
            actor=[True, False, False],
            keeper=[False, False, True],
        ),
        origin=(10.0, 40.0),
        target=(50.0, 30.0),
    )
    assert list(_field(m, "is_actor")) == [1.0, 0.0, 0.0]
    assert list(_field(m, "is_opponent")) == [0.0, 1.0, 1.0]
    assert list(_field(m, "is_keeper")) == [0.0, 0.0, 1.0]
    # The actor is a teammate but is flagged as the actor, not as a teammate,
    # so sum-pooling `is_teammate` counts available receivers.
    assert list(_field(m, "is_teammate")) == [0.0, 0.0, 0.0]


def test_is_teammate_counts_receivers_not_the_passer() -> None:
    m = tok.tokenise(
        **_players(
            [(10.0, 40.0), (40.0, 40.0), (60.0, 20.0)],
            teammate=[True, True, False],
            actor=[True, False, False],
        ),
        origin=(10.0, 40.0),
        target=(40.0, 40.0),
    )
    assert _field(m, "is_teammate").sum() == pytest.approx(1.0)
    assert _field(m, "is_opponent").sum() == pytest.approx(1.0)


def test_closer_to_goal_than_target_marks_covering_defenders() -> None:
    m = tok.tokenise(
        **_players([(90.0, 40.0), (50.0, 40.0)]),
        origin=(20.0, 40.0),
        target=(70.0, 40.0),
    )
    assert list(_field(m, "closer_to_goal_than_target")) == [1.0, 0.0]


# --------------------------------------------------------------------------- #
# Set semantics
# --------------------------------------------------------------------------- #


def test_an_empty_frame_yields_an_empty_set_not_a_zero_player() -> None:
    """A decision with no 360 frame has no players. Emitting a zero-filled token
    would assert that someone stood at the pitch corner."""
    m = tok.tokenise(**_players([]), origin=(20.0, 40.0), target=(80.0, 40.0))
    assert m.shape == (0, tok.TOKEN_DIM)


def test_tokenising_is_order_equivariant() -> None:
    """Permuting the input players permutes the rows and changes nothing else.
    This is the precondition for a permutation-invariant encoder to be
    meaningful."""
    xy = [(30.0, 20.0), (55.0, 44.0), (70.0, 61.0), (12.0, 33.0)]
    teammate = [True, False, True, False]
    base = tok.tokenise(
        **_players(xy, teammate=teammate), origin=(20.0, 40.0), target=(80.0, 40.0)
    )
    order = [2, 0, 3, 1]
    shuffled = tok.tokenise(
        **_players([xy[i] for i in order], teammate=[teammate[i] for i in order]),
        origin=(20.0, 40.0),
        target=(80.0, 40.0),
    )
    assert np.allclose(shuffled, base[order])


def test_mismatched_player_arrays_raise() -> None:
    with pytest.raises(ValueError, match="parallel"):
        tok.tokenise(
            player_x=np.array([1.0, 2.0]),
            player_y=np.array([1.0]),
            player_teammate=np.array([True, False]),
            player_actor=np.array([False, False]),
            player_keeper=np.array([False, False]),
            origin=(0.0, 0.0),
            target=(1.0, 1.0),
        )


def test_normalisation_keeps_every_dimension_order_one() -> None:
    """Off-pitch coordinates are real in StatsBomb 360 frames (measured range
    x -1.4..123.9, y -8.4..89.5), so bounds are loose rather than [0, 1]."""
    rng = np.random.default_rng(3)
    xy = [(float(x), float(y)) for x, y in rng.uniform([-5, -10], [125, 90], size=(50, 2))]
    m = tok.tokenise(**_players(xy), origin=(60.0, 40.0), target=(110.0, 40.0))
    assert np.all(np.abs(m) <= 2.0), "a token dimension escaped O(1)"


# --------------------------------------------------------------------------- #
# Config as ablation axes
# --------------------------------------------------------------------------- #


def test_excluding_the_actor_drops_exactly_one_token() -> None:
    kw = _players(
        [(10.0, 40.0), (50.0, 30.0)], teammate=[True, False], actor=[True, False]
    )
    with_actor = tok.tokenise(**kw, origin=(10.0, 40.0), target=(50.0, 30.0))
    without = tok.tokenise(
        **kw,
        origin=(10.0, 40.0),
        target=(50.0, 30.0),
        config=tok.TokenConfig(include_actor=False),
    )
    assert len(with_actor) == 2
    assert len(without) == 1
    assert _field(without, "is_opponent")[0] == 1.0


def test_excluding_teammates_keeps_the_actor_when_asked_for() -> None:
    """The actor is nominally a teammate; the two switches must not interfere."""
    kw = _players(
        [(10.0, 40.0), (40.0, 40.0), (60.0, 20.0)],
        teammate=[True, True, False],
        actor=[True, False, False],
    )
    m = tok.tokenise(
        **kw,
        origin=(10.0, 40.0),
        target=(60.0, 20.0),
        config=tok.TokenConfig(include_teammates=False),
    )
    assert len(m) == 2
    assert _field(m, "is_actor").sum() == pytest.approx(1.0)
    assert _field(m, "is_opponent").sum() == pytest.approx(1.0)


def test_max_players_bounds_the_set() -> None:
    xy = [(float(i), 40.0) for i in range(30)]
    m = tok.tokenise(
        **_players(xy),
        origin=(0.0, 40.0),
        target=(100.0, 40.0),
        config=tok.TokenConfig(max_players=22),
    )
    assert len(m) == 22


# --------------------------------------------------------------------------- #
# Padding and masking
# --------------------------------------------------------------------------- #


def test_padding_marks_real_players_and_zeroes_the_rest() -> None:
    sets = [
        np.ones((3, tok.TOKEN_DIM), dtype=np.float32),
        np.ones((5, tok.TOKEN_DIM), dtype=np.float32) * 2,
    ]
    padded, mask = tok.pad_token_batch(sets)
    assert padded.shape == (2, 5, tok.TOKEN_DIM)
    assert mask.shape == (2, 5)
    assert list(mask[0]) == [True, True, True, False, False]
    assert list(mask[1]) == [True] * 5
    assert np.all(padded[0, 3:] == 0.0)


def test_an_all_empty_batch_still_has_a_player_dimension() -> None:
    """A batch where every decision lacks a frame must stay a valid 3-D tensor,
    with the mask saying there is nobody in it."""
    padded, mask = tok.pad_token_batch([np.zeros((0, tok.TOKEN_DIM), dtype=np.float32)] * 4)
    assert padded.shape == (4, 1, tok.TOKEN_DIM)
    assert not mask.any()


def test_an_empty_list_of_sets_is_handled() -> None:
    padded, mask = tok.pad_token_batch([])
    assert padded.shape == (0, 0, tok.TOKEN_DIM)
    assert mask.shape == (0, 0)


def test_mask_counts_equal_the_input_cardinalities() -> None:
    rng = np.random.default_rng(11)
    sizes = rng.integers(0, 23, size=16)
    sets = [np.ones((int(n), tok.TOKEN_DIM), dtype=np.float32) for n in sizes]
    _, mask = tok.pad_token_batch(sets)
    assert list(mask.sum(axis=1)) == [int(n) for n in sizes]


# --------------------------------------------------------------------------- #
# The vectorised path must not drift from the reference
# --------------------------------------------------------------------------- #


def test_batch_tokenisation_matches_the_per_row_reference() -> None:
    """The guarantee that lets training use the fast path.

    Variable cardinalities, off-pitch coordinates and a degenerate (retain) lane
    are all present, because those are where a vectorised rewrite breaks.
    """
    rng = np.random.default_rng(42)
    rows = []
    for _ in range(30):
        n = int(rng.integers(0, 15))
        rows.append(
            {
                "x": rng.uniform(-5, 125, n),
                "y": rng.uniform(-10, 90, n),
                "teammate": rng.random(n) < 0.5,
                "actor": np.zeros(n, dtype=bool),
                "keeper": rng.random(n) < 0.1,
                "origin": tuple(rng.uniform([0, 0], [120, 80])),
                "target": tuple(rng.uniform([0, 0], [120, 80])),
            }
        )
    for r in rows:
        if len(r["x"]):
            r["actor"][0] = True
            r["teammate"][0] = True
    # One retain candidate: origin == target, the degenerate-lane branch.
    rows[0]["target"] = rows[0]["origin"]

    width = 22
    counts = np.array([len(r["x"]) for r in rows])
    offsets = np.concatenate([[0], np.cumsum(counts)])
    flat = {
        "player_x": np.concatenate([r["x"] for r in rows]) if counts.sum() else np.array([]),
        "player_y": np.concatenate([r["y"] for r in rows]) if counts.sum() else np.array([]),
        "player_teammate": np.concatenate([r["teammate"] for r in rows]),
        "player_actor": np.concatenate([r["actor"] for r in rows]),
        "player_keeper": np.concatenate([r["keeper"] for r in rows]),
    }
    padded, mask = tok.pad_player_arrays(values=flat, offsets=offsets, max_players=width)

    batched, batch_mask = tok.tokenise_batch(
        **padded,
        mask=mask,
        origin=np.array([r["origin"] for r in rows]),
        target=np.array([r["target"] for r in rows]),
    )

    for i, r in enumerate(rows):
        reference = tok.tokenise(
            player_x=r["x"],
            player_y=r["y"],
            player_teammate=r["teammate"],
            player_actor=r["actor"],
            player_keeper=r["keeper"],
            origin=r["origin"],
            target=r["target"],
        )
        n = len(reference)
        assert int(batch_mask[i].sum()) == n, f"row {i} cardinality"
        assert np.allclose(batched[i, :n], reference, atol=1e-5), f"row {i} tokens"
        assert np.all(batched[i, n:] == 0.0), f"row {i} padding not zeroed"


def test_padding_rejects_a_decision_wider_than_the_cap() -> None:
    """Silently truncating would drop players without saying so."""
    offsets = np.array([0, 25])
    with pytest.raises(ValueError, match="above max_players"):
        tok.pad_player_arrays(
            values={"player_x": np.arange(25.0)}, offsets=offsets, max_players=22
        )


def test_padding_places_players_in_their_own_rows() -> None:
    offsets = np.array([0, 2, 2, 5])
    padded, mask = tok.pad_player_arrays(
        values={"player_x": np.array([1.0, 2.0, 3.0, 4.0, 5.0])},
        offsets=offsets,
        max_players=6,
    )
    assert list(mask.sum(axis=1)) == [2, 0, 3]
    assert list(padded["player_x"][0, :2]) == [1.0, 2.0]
    assert list(padded["player_x"][2, :3]) == [3.0, 4.0, 5.0]
    assert padded["player_x"][1].sum() == 0.0
