"""Feature extraction for (state, candidate) pairs.

Produces one flat record per candidate action, ready for Parquet. Three rules
govern what may appear here:

1. **Nothing observed after the action.** No outcome, no recipient, no
   possession-level aggregate (AGENTS.md §2.4).
2. **No player identity.** A model that learns "elite players pass well" and then
   rates elite players highly is circular.
3. **Visibility is a feature, not a silent omission.** How much the camera saw is
   recorded explicitly so downstream models can condition on their own
   uncertainty (MODEL_RESEARCH.md §7.3).

``observed`` is the selection **label**, emitted alongside the features but never
treated as one. :data:`LABEL_COLUMNS` and :data:`FEATURE_COLUMNS` keep the
distinction machine-checkable, and ``tests/test_extraction.py`` enforces it.
"""

from __future__ import annotations

import math
from typing import Any

from beyond_the_result.features import geometry as geo
from beyond_the_result.features.action_menu import (
    ActionType,
    Candidate,
    DecisionState,
    MenuConfig,
)

#: Play patterns, as a stable ordered vocabulary. Index is the encoded value;
#: an unseen pattern maps to -1 rather than silently colliding with index 0.
PLAY_PATTERNS: tuple[str, ...] = (
    "Regular Play",
    "From Throw In",
    "From Free Kick",
    "From Goal Kick",
    "From Corner",
    "From Kick Off",
    "From Keeper",
    "From Counter",
    "Other",
)

#: Sentinel for "no opponent was visible, so this distance is unknown".
#: Distinct from a large distance, which would assert that nobody was near.
UNKNOWN_DISTANCE: float = -1.0

#: Columns that identify a row. Not features.
KEY_COLUMNS: tuple[str, ...] = ("match_id", "event_id", "candidate_index")

#: Columns that are labels or targets. Never inputs to a model.
LABEL_COLUMNS: tuple[str, ...] = ("observed",)

#: Columns a model may consume.
FEATURE_COLUMNS: tuple[str, ...] = (
    # action identity
    "action_type_pass",
    "action_type_shoot",
    "action_type_carry",
    "action_type_retain",
    "is_teammate_target",
    # origin geometry
    "origin_x",
    "origin_y",
    "origin_distance_to_goal",
    "origin_angle_to_goal",
    # target geometry
    "target_x",
    "target_y",
    "target_distance_to_goal",
    "target_angle_to_goal",
    # the action itself
    "action_length",
    "action_bearing_rel_goal",
    "progression",
    "is_forward",
    # defensive context
    "opponents_in_lane",
    "nearest_opponent_at_origin",
    "nearest_opponent_at_target",
    "opponents_closer_to_goal_than_target",
    # visibility / uncertainty
    "has_frame",
    "n_visible_opponents",
    "n_visible_teammates",
    "target_visible",
    # match context
    "under_pressure",
    "period",
    "minute",
    "play_pattern_code",
)

ALL_COLUMNS: tuple[str, ...] = KEY_COLUMNS + FEATURE_COLUMNS + LABEL_COLUMNS


def encode_play_pattern(name: str) -> int:
    """Map a play pattern to a stable integer code; -1 when unrecognised."""
    try:
        return PLAY_PATTERNS.index(name)
    except ValueError:
        return -1


def _bearing_relative_to_goal(origin: geo.Point, target: geo.Point) -> float:
    """Angle between the action and the direction of the goal, in radians.

    0 means straight at goal; pi means directly backwards. Wrapped to [0, pi] so
    left and right are symmetric, which they are for this purpose.
    """
    to_goal = geo.direction(origin, geo.GOAL_CENTRE)
    to_target = geo.direction(origin, target)
    diff = abs(to_target - to_goal) % (2 * math.pi)
    return min(diff, 2 * math.pi - diff)


def extract(
    state: DecisionState,
    candidate: Candidate,
    candidate_index: int,
    cfg: MenuConfig | None = None,
) -> dict[str, Any]:
    """Build one flat feature record for a single candidate action."""
    cfg = cfg or MenuConfig()
    opponents = state.opponent_locations
    target = candidate.target

    nearest_origin = geo.nearest_distance(state.origin, opponents)
    nearest_target = geo.nearest_distance(target, opponents)

    record: dict[str, Any] = {
        # keys
        "match_id": state.match_id,
        "event_id": state.event_id,
        "candidate_index": candidate_index,
        # action identity
        "action_type_pass": candidate.action_type is ActionType.PASS,
        "action_type_shoot": candidate.action_type is ActionType.SHOOT,
        "action_type_carry": candidate.action_type is ActionType.CARRY,
        "action_type_retain": candidate.action_type is ActionType.RETAIN,
        "is_teammate_target": candidate.teammate_index is not None,
        # origin geometry
        "origin_x": state.origin[0],
        "origin_y": state.origin[1],
        "origin_distance_to_goal": geo.distance_to_goal(state.origin),
        "origin_angle_to_goal": geo.angle_to_goal(state.origin),
        # target geometry
        "target_x": target[0],
        "target_y": target[1],
        "target_distance_to_goal": geo.distance_to_goal(target),
        "target_angle_to_goal": geo.angle_to_goal(target),
        # the action
        "action_length": geo.distance(state.origin, target),
        "action_bearing_rel_goal": _bearing_relative_to_goal(state.origin, target),
        "progression": geo.progression(state.origin, target),
        "is_forward": geo.is_forward(state.origin, target),
        # defensive context
        "opponents_in_lane": geo.opponents_in_lane(
            state.origin, target, opponents, corridor_half_width=cfg.corridor_half_width
        ),
        "nearest_opponent_at_origin": (
            UNKNOWN_DISTANCE if nearest_origin is None else nearest_origin
        ),
        "nearest_opponent_at_target": (
            UNKNOWN_DISTANCE if nearest_target is None else nearest_target
        ),
        "opponents_closer_to_goal_than_target": sum(
            1 for o in opponents if geo.distance_to_goal(o) < geo.distance_to_goal(target)
        ),
        # visibility / uncertainty
        "has_frame": state.has_frame,
        "n_visible_opponents": state.n_visible_opponents,
        "n_visible_teammates": state.n_visible_teammates,
        "target_visible": candidate.target_visible,
        # match context
        "under_pressure": state.under_pressure,
        "period": state.period,
        "minute": state.minute,
        "play_pattern_code": encode_play_pattern(state.play_pattern),
        # label
        "observed": candidate.observed,
    }
    return record


def extract_menu(
    state: DecisionState,
    candidates: list[Candidate],
    cfg: MenuConfig | None = None,
) -> list[dict[str, Any]]:
    """Feature records for every candidate in one decision's menu."""
    return [extract(state, c, i, cfg) for i, c in enumerate(candidates)]
