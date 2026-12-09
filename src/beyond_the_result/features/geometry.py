"""Pitch geometry primitives.

Pure functions over coordinates. No I/O, no model state, no dataset knowledge —
which makes every one of them cheaply testable, and keeps the geometric
assumptions in one auditable place.

Coordinate frame
----------------
StatsBomb's frame is used throughout: a 120 x 80 pitch with the origin at the
top-left of the attacking direction, x increasing towards the goal being
attacked, y increasing across the pitch. Both the event ``location`` and the
freeze-frame player locations use it, so no conversion is needed inside a match.

Distances are therefore in StatsBomb units, not metres. One unit is roughly
0.875 m along x (105 m / 120) and 0.85 m along y (68 m / 80); the frame is
very slightly anisotropic. :data:`UNITS_TO_METRES` records this so that
cross-dataset comparisons against DFL (metric) can convert explicitly rather
than silently assuming the frames match.
"""

from __future__ import annotations

import math

#: Pitch dimensions in StatsBomb units.
PITCH_LENGTH: float = 120.0
PITCH_WIDTH: float = 80.0

#: Centre of the goal being attacked, and the goalposts.
GOAL_CENTRE: tuple[float, float] = (120.0, 40.0)
GOAL_LEFT_POST: tuple[float, float] = (120.0, 36.0)
GOAL_RIGHT_POST: tuple[float, float] = (120.0, 44.0)

#: Approximate conversion to metres, for comparisons against metric datasets.
UNITS_TO_METRES: tuple[float, float] = (105.0 / PITCH_LENGTH, 68.0 / PITCH_WIDTH)

Point = tuple[float, float]


def distance(a: Point, b: Point) -> float:
    """Euclidean distance in StatsBomb units."""
    return math.hypot(b[0] - a[0], b[1] - a[1])


def distance_metres(a: Point, b: Point) -> float:
    """Euclidean distance in metres, applying the anisotropic unit scale."""
    sx, sy = UNITS_TO_METRES
    return math.hypot((b[0] - a[0]) * sx, (b[1] - a[1]) * sy)


def distance_to_goal(p: Point) -> float:
    """Distance from a point to the centre of the goal being attacked."""
    return distance(p, GOAL_CENTRE)


def angle_to_goal(p: Point) -> float:
    """Angle subtended by the goalmouth at a point, in radians.

    This is the standard xG shot-angle feature: the wider the visible goalmouth,
    the easier the shot. Returns 0.0 on the goal line outside the posts, where
    the subtended angle genuinely collapses.
    """
    ax, ay = GOAL_LEFT_POST[0] - p[0], GOAL_LEFT_POST[1] - p[1]
    bx, by = GOAL_RIGHT_POST[0] - p[0], GOAL_RIGHT_POST[1] - p[1]
    na, nb = math.hypot(ax, ay), math.hypot(bx, by)
    if na == 0.0 or nb == 0.0:
        return 0.0
    cos = max(-1.0, min(1.0, (ax * bx + ay * by) / (na * nb)))
    return math.acos(cos)


def direction(a: Point, b: Point) -> float:
    """Bearing from ``a`` to ``b`` in radians, measured from the +x axis."""
    return math.atan2(b[1] - a[1], b[0] - a[0])


def point_to_segment_distance(p: Point, a: Point, b: Point) -> float:
    """Shortest distance from point ``p`` to the line segment ``a``-``b``.

    Used for passing-lane occupancy. A segment rather than an infinite line
    matters: a defender standing well behind the passer is not in the lane, and
    an infinite-line distance would wrongly count them.
    """
    ax, ay = a
    bx, by = b
    px, py = p
    dx, dy = bx - ax, by - ay
    seg_len_sq = dx * dx + dy * dy
    if seg_len_sq == 0.0:
        return math.hypot(px - ax, py - ay)
    t = ((px - ax) * dx + (py - ay) * dy) / seg_len_sq
    t = max(0.0, min(1.0, t))
    return math.hypot(px - (ax + t * dx), py - (ay + t * dy))


def opponents_in_lane(
    origin: Point,
    target: Point,
    opponents: list[Point],
    *,
    corridor_half_width: float = 3.0,
) -> int:
    """Count opponents inside the passing corridor from ``origin`` to ``target``.

    ``corridor_half_width`` is in StatsBomb units; 3.0 is roughly 2.6 m either
    side of the line. The value is a modelling choice that affects every
    downstream number, so it is a named parameter and an ablation axis rather
    than a magic constant.
    """
    return sum(
        1 for o in opponents if point_to_segment_distance(o, origin, target) <= corridor_half_width
    )


def nearest_distance(p: Point, others: list[Point]) -> float | None:
    """Distance to the closest of ``others``, or None when the list is empty.

    None is meaningful here: it says "no opponent was visible", which is not the
    same as "no opponent was near". Callers must not coerce it to a large number
    without recording that they did.
    """
    if not others:
        return None
    return min(distance(p, o) for o in others)


def is_forward(origin: Point, target: Point) -> bool:
    """Whether the ball moves towards the goal being attacked."""
    return target[0] > origin[0]


def progression(origin: Point, target: Point) -> float:
    """Reduction in distance to goal. Positive means progress towards the goal."""
    return distance_to_goal(origin) - distance_to_goal(target)


def in_polygon(p: Point, polygon: list[Point]) -> bool:
    """Ray-casting point-in-polygon test.

    Applied to the ``visible_area`` polygon of a 360 frame, this answers the
    question the project's central limitation turns on: *was this part of the
    pitch actually observed?* A candidate destination outside the visible area
    is a guess, and must be flagged as one rather than scored as if it were seen.
    """
    if len(polygon) < 3:
        return False
    x, y = p
    inside = False
    n = len(polygon)
    for i in range(n):
        x1, y1 = polygon[i]
        x2, y2 = polygon[(i + 1) % n]
        if (y1 > y) != (y2 > y):
            x_cross = (x2 - x1) * (y - y1) / (y2 - y1) + x1
            if x < x_cross:
                inside = not inside
    return inside


def clamp_to_pitch(p: Point) -> Point:
    """Clamp a point inside the pitch rectangle."""
    return (
        max(0.0, min(PITCH_LENGTH, p[0])),
        max(0.0, min(PITCH_WIDTH, p[1])),
    )


def parse_visible_area(raw: list[float] | None) -> list[Point]:
    """Convert StatsBomb's flat ``visible_area`` list into (x, y) pairs.

    The field is stored as ``[x1, y1, x2, y2, ...]``. Returns an empty list for
    missing or malformed input rather than raising, because a missing polygon is
    a normal data condition (see docs/datasets/dataset_metadata.md).
    """
    if not raw or len(raw) < 6 or len(raw) % 2 != 0:
        return []
    return [(raw[i], raw[i + 1]) for i in range(0, len(raw), 2)]
