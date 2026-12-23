"""Turn a player set plus a candidate action into model input tensors.

This is the representation the whole of Phase 3 rests on, so it is deliberately
pure NumPy: no torch, no I/O, fully unit-testable.

**The experimental design encoded here.** The gradient-boosting baseline
(``models/baselines.py``) consumes 29 flat features, four of which are
*aggregates of the freeze frame*:

    opponents_in_lane
    nearest_opponent_at_origin
    nearest_opponent_at_target
    opponents_closer_to_goal_than_target

Those four are exactly the summaries MODEL_RESEARCH.md §6.2 argues destroy
information a set preserves. So the set models are given the players themselves
and are **denied those four aggregates** (:data:`AGGREGATE_COLUMNS`). Handing
them over would make the comparison vacuous: the model would be asked whether a
set encoder beats an aggregation while being given the aggregation. The split
makes "does the set representation beat the summary?" a well-posed question.

**Tokens are candidate-relative.** A player's relevance is not a property of the
player; it is a property of the player *with respect to the action being
considered*. The same defender is decisive for one pass and irrelevant for the
next. So the token carries where the player sits relative to this candidate's
origin, target, and passing lane.

**Pooling note.** Two of the GBM's aggregates are minima (`nearest_opponent_*`).
Sum-pooling alone cannot represent a minimum, so a Deep Sets model restricted to
sum-pooling would be handicapped by the architecture rather than by the
representation. :func:`beyond_the_result.models.neural` therefore pools with
sum, mean *and* max (Corso et al., 2020, 'Principal Neighbourhood Aggregation'),
which makes every GBM aggregate recoverable in principle.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from beyond_the_result.features import geometry as geo
from beyond_the_result.features.extraction import FEATURE_COLUMNS

#: Freeze-frame aggregates withheld from the set models. See the module
#: docstring: giving these to a set encoder would answer nothing.
AGGREGATE_COLUMNS: tuple[str, ...] = (
    "opponents_in_lane",
    "nearest_opponent_at_origin",
    "nearest_opponent_at_target",
    "opponents_closer_to_goal_than_target",
)

#: What a set model sees as its fixed-width context vector: everything the GBM
#: gets except the four freeze-frame aggregates. Visibility counts stay in --
#: they describe how much was *seen*, which the model must condition on
#: (MODEL_RESEARCH.md §7.3); they say nothing about where anyone stood.
CONTEXT_COLUMNS: tuple[str, ...] = tuple(
    c for c in FEATURE_COLUMNS if c not in AGGREGATE_COLUMNS
)

#: Names of the per-player token dimensions, in order. Kept as data so tests,
#: reports and attention plots can label axes without hard-coding indices.
TOKEN_FIELDS: tuple[str, ...] = (
    # absolute position on the pitch
    "x_norm",
    "y_norm",
    # position relative to where the ball is now
    "dx_origin",
    "dy_origin",
    "dist_origin",
    # position relative to where this candidate sends it
    "dx_target",
    "dy_target",
    "dist_target",
    # position relative to the passing lane itself
    "dist_to_lane",
    "along_lane",
    # role flags
    "is_teammate",
    "is_opponent",
    "is_actor",
    "is_keeper",
    # goal-side geometry
    "closer_to_goal_than_target",
    "dist_to_goal",
)

TOKEN_DIM: int = len(TOKEN_FIELDS)


@dataclass(frozen=True)
class TokenConfig:
    """How players are turned into tokens. Every field is an ablation axis.

    Mirrors :class:`~beyond_the_result.features.action_menu.MenuConfig`: the
    defaults are considered, not sacred.
    """

    #: Drop the actor's own token. The actor is the one player whose position is
    #: already the candidate's origin, so the token is near-redundant -- but it
    #: is kept by default because "is redundant" is a claim to be tested.
    include_actor: bool = True
    #: Include teammates as well as opponents. Teammates matter for a pass that
    #: is not aimed at them (an outlet, a decoy run).
    include_teammates: bool = True
    #: Hard cap on tokens per decision. 22 covers a full frame; frames never
    #: exceed it, so this is a safety bound, not a sampling policy.
    max_players: int = 22
    #: Divide distances by pitch length so every token dimension is O(1).
    normalise: bool = True


def _normalisers(cfg: TokenConfig) -> tuple[float, float]:
    """Scale factors for x-like and y-like quantities."""
    if not cfg.normalise:
        return 1.0, 1.0
    return geo.PITCH_LENGTH, geo.PITCH_WIDTH


def tokenise(
    *,
    player_x: np.ndarray,
    player_y: np.ndarray,
    player_teammate: np.ndarray,
    player_actor: np.ndarray,
    player_keeper: np.ndarray,
    origin: tuple[float, float],
    target: tuple[float, float],
    config: TokenConfig | None = None,
) -> np.ndarray:
    """Build the ``(n_players, TOKEN_DIM)`` token matrix for one candidate.

    Fully vectorised over players. Returns an empty ``(0, TOKEN_DIM)`` array for
    a decision with no freeze frame -- an empty set, which is what it is, rather
    than a zero-filled one, which would assert that players stood at the origin.

    Args:
        player_*: Parallel arrays from the player-set table.
        origin: Where the ball is.
        target: Where this candidate sends it.
        config: Tokenisation options.
    """
    cfg = config or TokenConfig()
    px = np.asarray(player_x, dtype=np.float64).ravel()
    py = np.asarray(player_y, dtype=np.float64).ravel()
    teammate = np.asarray(player_teammate, dtype=bool).ravel()
    actor = np.asarray(player_actor, dtype=bool).ravel()
    keeper = np.asarray(player_keeper, dtype=bool).ravel()

    if not (len(px) == len(py) == len(teammate) == len(actor) == len(keeper)):
        raise ValueError(
            "player arrays must be parallel: got lengths "
            f"{len(px)}, {len(py)}, {len(teammate)}, {len(actor)}, {len(keeper)}"
        )

    keep = np.ones(len(px), dtype=bool)
    if not cfg.include_actor:
        keep &= ~actor
    if not cfg.include_teammates:
        # The actor is nominally a teammate; dropping teammates must not
        # silently drop the actor too when the actor was asked for.
        keep &= (~teammate) | actor
    px, py = px[keep], py[keep]
    teammate, actor, keeper = teammate[keep], actor[keep], keeper[keep]

    if len(px) > cfg.max_players:
        px, py = px[: cfg.max_players], py[: cfg.max_players]
        teammate = teammate[: cfg.max_players]
        actor = actor[: cfg.max_players]
        keeper = keeper[: cfg.max_players]

    n = len(px)
    if n == 0:
        return np.zeros((0, TOKEN_DIM), dtype=np.float32)

    sx, sy = _normalisers(cfg)
    ox, oy = float(origin[0]), float(origin[1])
    tx, ty = float(target[0]), float(target[1])
    gx, gy = geo.GOAL_CENTRE

    dx_o, dy_o = px - ox, py - oy
    dx_t, dy_t = px - tx, py - ty
    dist_o = np.hypot(dx_o, dy_o)
    dist_t = np.hypot(dx_t, dy_t)
    dist_g = np.hypot(px - gx, py - gy)

    lane_dist, lane_t = _lane_geometry(px, py, (ox, oy), (tx, ty))

    out = np.empty((n, TOKEN_DIM), dtype=np.float32)
    out[:, 0] = px / sx
    out[:, 1] = py / sy
    out[:, 2] = dx_o / sx
    out[:, 3] = dy_o / sy
    out[:, 4] = dist_o / sx
    out[:, 5] = dx_t / sx
    out[:, 6] = dy_t / sy
    out[:, 7] = dist_t / sx
    out[:, 8] = lane_dist / sx
    out[:, 9] = lane_t
    out[:, 10] = teammate & ~actor
    out[:, 11] = ~teammate
    out[:, 12] = actor
    out[:, 13] = keeper
    out[:, 14] = px > tx  # between the target and the goal it attacks
    out[:, 15] = dist_g / sx
    return out


def _lane_geometry(
    px: np.ndarray,
    py: np.ndarray,
    origin: tuple[float, float],
    target: tuple[float, float],
) -> tuple[np.ndarray, np.ndarray]:
    """Perpendicular distance to the origin-target segment, and position along it.

    ``along_lane`` is the clamped projection parameter: 0 at the origin, 1 at the
    target. Together the pair localises a player with respect to the lane, which
    is the geometry a passing decision actually turns on -- and the thing
    ``opponents_in_lane`` reduces to a single count.

    A degenerate lane (origin == target, i.e. a retain candidate) has no
    direction, so distance falls back to distance-from-origin and ``along_lane``
    is 0.
    """
    ox, oy = origin
    tx, ty = target
    vx, vy = tx - ox, ty - oy
    length_sq = vx * vx + vy * vy
    if length_sq <= 0.0:
        return np.hypot(px - ox, py - oy), np.zeros(len(px))
    t = np.clip(((px - ox) * vx + (py - oy) * vy) / length_sq, 0.0, 1.0)
    cx, cy = ox + t * vx, oy + t * vy
    return np.hypot(px - cx, py - cy), t


def pad_token_batch(
    token_sets: list[np.ndarray], max_players: int | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Stack variable-length token sets into a padded batch plus a mask.

    Returns ``(tokens, mask)`` of shapes ``(batch, max_n, TOKEN_DIM)`` and
    ``(batch, max_n)``. ``mask`` is True where a real player sits. Padding is
    zeros, which is **only** safe because every consumer multiplies by the mask;
    nothing downstream may read a padded row.
    """
    if not token_sets:
        return (
            np.zeros((0, 0, TOKEN_DIM), dtype=np.float32),
            np.zeros((0, 0), dtype=bool),
        )
    widest = max_players or max((len(t) for t in token_sets), default=0)
    widest = max(widest, 1)  # a batch of all-empty sets still needs a dimension
    tokens = np.zeros((len(token_sets), widest, TOKEN_DIM), dtype=np.float32)
    mask = np.zeros((len(token_sets), widest), dtype=bool)
    for i, t in enumerate(token_sets):
        n = min(len(t), widest)
        if n:
            tokens[i, :n] = t[:n]
            mask[i, :n] = True
    return tokens, mask


def context_vector(row: Any) -> np.ndarray:
    """The fixed-width context features for one candidate row.

    Reads :data:`CONTEXT_COLUMNS` by name, so a change to the feature set cannot
    silently reorder the vector.
    """
    return np.asarray([float(row[c]) for c in CONTEXT_COLUMNS], dtype=np.float32)


CONTEXT_DIM: int = len(CONTEXT_COLUMNS)


# --------------------------------------------------------------------------- #
# Vectorised path
# --------------------------------------------------------------------------- #
#
# `tokenise` handles one decision at a time, which is the readable reference but
# far too slow to run per epoch over ~194k rows. `tokenise_batch` computes the
# same thing across a whole padded batch at once. The two are kept honest by
# `tests/test_tokens.py::test_batch_tokenisation_matches_the_per_row_reference`,
# which asserts exact agreement -- so the fast path cannot silently drift from
# the tested one.


def pad_player_arrays(
    *,
    values: dict[str, np.ndarray],
    offsets: np.ndarray,
    max_players: int,
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Pad Arrow list-column values into dense ``(n_rows, max_players)`` arrays.

    Args:
        values: Flat concatenated arrays, one per player attribute, as an Arrow
            ``ListArray`` stores them.
        offsets: ``(n_rows + 1,)`` row boundaries into those flat arrays.
        max_players: Width of the padded output.

    Returns:
        ``(padded, mask)``. ``mask`` is True where a real player sits.
    """
    n_rows = len(offsets) - 1
    counts = np.diff(offsets)
    if np.any(counts > max_players):
        raise ValueError(
            f"a decision holds {int(counts.max())} players, above max_players="
            f"{max_players}"
        )
    # Column index each flat element lands in: its rank within its own row.
    row_of = np.repeat(np.arange(n_rows), counts)
    col_of = np.arange(len(row_of)) - np.repeat(offsets[:-1], counts)

    mask = np.zeros((n_rows, max_players), dtype=bool)
    mask[row_of, col_of] = True
    padded = {}
    for name, flat in values.items():
        out = np.zeros((n_rows, max_players), dtype=np.float32)
        out[row_of, col_of] = np.asarray(flat, dtype=np.float32)
        padded[name] = out
    return padded, mask


def tokenise_batch(
    *,
    player_x: np.ndarray,
    player_y: np.ndarray,
    player_teammate: np.ndarray,
    player_actor: np.ndarray,
    player_keeper: np.ndarray,
    mask: np.ndarray,
    origin: np.ndarray,
    target: np.ndarray,
    config: TokenConfig | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Vectorised equivalent of :func:`tokenise` over a padded batch.

    Args:
        player_*: ``(n_rows, max_players)`` padded attributes.
        mask: ``(n_rows, max_players)`` True where a real player sits.
        origin: ``(n_rows, 2)`` ball location per decision.
        target: ``(n_rows, 2)`` candidate destination per decision.
        config: Tokenisation options. ``max_players`` is not applied here; the
            batch width already fixes it.

    Returns:
        ``(tokens, mask)`` of shapes ``(n_rows, max_players, TOKEN_DIM)`` and
        ``(n_rows, max_players)``. Padded rows are zeroed.
    """
    cfg = config or TokenConfig()
    px = np.asarray(player_x, dtype=np.float64)
    py = np.asarray(player_y, dtype=np.float64)
    teammate = np.asarray(player_teammate) > 0.5
    actor = np.asarray(player_actor) > 0.5
    keeper = np.asarray(player_keeper) > 0.5
    keep = np.asarray(mask, dtype=bool).copy()

    if not cfg.include_actor:
        keep &= ~actor
    if not cfg.include_teammates:
        keep &= (~teammate) | actor

    sx, sy = _normalisers(cfg)
    ox = np.asarray(origin, dtype=np.float64)[:, 0:1]
    oy = np.asarray(origin, dtype=np.float64)[:, 1:2]
    tx = np.asarray(target, dtype=np.float64)[:, 0:1]
    ty = np.asarray(target, dtype=np.float64)[:, 1:2]
    gx, gy = geo.GOAL_CENTRE

    dx_o, dy_o = px - ox, py - oy
    dx_t, dy_t = px - tx, py - ty

    vx, vy = tx - ox, ty - oy
    length_sq = vx * vx + vy * vy
    degenerate = length_sq <= 0.0
    safe_len = np.where(degenerate, 1.0, length_sq)
    t = np.clip((dx_o * vx + dy_o * vy) / safe_len, 0.0, 1.0)
    t = np.where(degenerate, 0.0, t)
    lane_dist = np.where(
        degenerate,
        np.hypot(dx_o, dy_o),
        np.hypot(px - (ox + t * vx), py - (oy + t * vy)),
    )

    n_rows, width = px.shape
    out = np.zeros((n_rows, width, TOKEN_DIM), dtype=np.float32)
    out[:, :, 0] = px / sx
    out[:, :, 1] = py / sy
    out[:, :, 2] = dx_o / sx
    out[:, :, 3] = dy_o / sy
    out[:, :, 4] = np.hypot(dx_o, dy_o) / sx
    out[:, :, 5] = dx_t / sx
    out[:, :, 6] = dy_t / sy
    out[:, :, 7] = np.hypot(dx_t, dy_t) / sx
    out[:, :, 8] = lane_dist / sx
    out[:, :, 9] = t
    out[:, :, 10] = teammate & ~actor
    out[:, :, 11] = ~teammate
    out[:, :, 12] = actor
    out[:, :, 13] = keeper
    out[:, :, 14] = px > tx
    out[:, :, 15] = np.hypot(px - gx, py - gy) / sx

    out *= keep[:, :, np.newaxis]
    return out, keep
