"""Tests for the pitch-geometry primitives.

Pure, fast, no data required. These functions sit underneath every feature, so a
silent error here would corrupt every downstream number without being visible.
"""

from __future__ import annotations

import math

import pytest

from beyond_the_result.features import geometry as geo

# --------------------------------------------------------------------------- #
# Distances
# --------------------------------------------------------------------------- #


def test_distance_is_symmetric_and_zero_on_identity() -> None:
    a, b = (10.0, 20.0), (40.0, 60.0)
    assert geo.distance(a, b) == pytest.approx(geo.distance(b, a))
    assert geo.distance(a, a) == 0.0


def test_distance_matches_pythagoras() -> None:
    assert geo.distance((0.0, 0.0), (3.0, 4.0)) == pytest.approx(5.0)


def test_distance_to_goal_is_zero_at_the_goal() -> None:
    assert geo.distance_to_goal(geo.GOAL_CENTRE) == pytest.approx(0.0)


def test_distance_metres_is_smaller_than_units_because_the_pitch_is_shorter() -> None:
    """105 m over 120 units, so metric distances compress."""
    a, b = (0.0, 40.0), (120.0, 40.0)
    assert geo.distance(a, b) == pytest.approx(120.0)
    assert geo.distance_metres(a, b) == pytest.approx(105.0)


# --------------------------------------------------------------------------- #
# Angles
# --------------------------------------------------------------------------- #


def test_angle_to_goal_is_widest_directly_in_front() -> None:
    central = geo.angle_to_goal((110.0, 40.0))
    wide = geo.angle_to_goal((110.0, 5.0))
    assert central > wide


def test_angle_to_goal_shrinks_with_distance() -> None:
    near = geo.angle_to_goal((110.0, 40.0))
    far = geo.angle_to_goal((60.0, 40.0))
    assert near > far


def test_angle_to_goal_handles_the_goal_line_without_crashing() -> None:
    assert geo.angle_to_goal(geo.GOAL_LEFT_POST) == pytest.approx(0.0, abs=1e-9)


def test_direction_points_towards_the_target() -> None:
    assert geo.direction((0.0, 0.0), (1.0, 0.0)) == pytest.approx(0.0)
    assert geo.direction((0.0, 0.0), (0.0, 1.0)) == pytest.approx(math.pi / 2)


# --------------------------------------------------------------------------- #
# Passing lanes
# --------------------------------------------------------------------------- #


def test_point_on_the_segment_has_zero_distance() -> None:
    assert geo.point_to_segment_distance((5.0, 0.0), (0.0, 0.0), (10.0, 0.0)) == pytest.approx(0.0)


def test_point_beyond_the_segment_end_measures_to_the_endpoint() -> None:
    """A defender behind the passer is not in the lane; segment != infinite line."""
    d = geo.point_to_segment_distance((-5.0, 0.0), (0.0, 0.0), (10.0, 0.0))
    assert d == pytest.approx(5.0)


def test_degenerate_segment_falls_back_to_point_distance() -> None:
    assert geo.point_to_segment_distance((3.0, 4.0), (0.0, 0.0), (0.0, 0.0)) == pytest.approx(5.0)


def test_opponents_in_lane_counts_only_those_inside_the_corridor() -> None:
    origin, target = (0.0, 40.0), (40.0, 40.0)
    opponents = [
        (20.0, 40.0),  # dead centre of the lane
        (20.0, 42.0),  # just inside a 3.0 corridor
        (20.0, 50.0),  # well outside
        (-10.0, 40.0),  # behind the passer
    ]
    assert geo.opponents_in_lane(origin, target, opponents, corridor_half_width=3.0) == 2


def test_corridor_width_changes_the_count() -> None:
    """The corridor is a modelling choice, so it must actually be a parameter."""
    origin, target = (0.0, 40.0), (40.0, 40.0)
    opponents = [(20.0, 45.0)]
    assert geo.opponents_in_lane(origin, target, opponents, corridor_half_width=3.0) == 0
    assert geo.opponents_in_lane(origin, target, opponents, corridor_half_width=6.0) == 1


def test_nearest_distance_returns_none_when_nothing_is_visible() -> None:
    """None means 'nobody seen', which is not the same as 'nobody near'."""
    assert geo.nearest_distance((0.0, 0.0), []) is None
    assert geo.nearest_distance((0.0, 0.0), [(3.0, 4.0), (10.0, 0.0)]) == pytest.approx(5.0)


# --------------------------------------------------------------------------- #
# Progression
# --------------------------------------------------------------------------- #


def test_is_forward_follows_the_attacking_direction() -> None:
    assert geo.is_forward((10.0, 40.0), (20.0, 40.0))
    assert not geo.is_forward((20.0, 40.0), (10.0, 40.0))


def test_progression_is_positive_towards_goal_and_negative_away() -> None:
    assert geo.progression((10.0, 40.0), (30.0, 40.0)) == pytest.approx(20.0)
    assert geo.progression((30.0, 40.0), (10.0, 40.0)) == pytest.approx(-20.0)


# --------------------------------------------------------------------------- #
# Visible area
# --------------------------------------------------------------------------- #


def test_in_polygon_for_a_simple_square() -> None:
    square = [(0.0, 0.0), (10.0, 0.0), (10.0, 10.0), (0.0, 10.0)]
    assert geo.in_polygon((5.0, 5.0), square)
    assert not geo.in_polygon((15.0, 5.0), square)
    assert not geo.in_polygon((5.0, -1.0), square)


def test_in_polygon_rejects_degenerate_polygons() -> None:
    assert not geo.in_polygon((0.0, 0.0), [])
    assert not geo.in_polygon((0.0, 0.0), [(0.0, 0.0), (1.0, 1.0)])


def test_parse_visible_area_pairs_coordinates() -> None:
    assert geo.parse_visible_area([0.0, 1.0, 2.0, 3.0, 4.0, 5.0]) == [
        (0.0, 1.0),
        (2.0, 3.0),
        (4.0, 5.0),
    ]


def test_parse_visible_area_tolerates_missing_or_malformed_input() -> None:
    """Missing polygons are a normal data condition, not an error."""
    assert geo.parse_visible_area(None) == []
    assert geo.parse_visible_area([]) == []
    assert geo.parse_visible_area([1.0, 2.0]) == []  # too few points for a polygon
    assert geo.parse_visible_area([1.0, 2.0, 3.0, 4.0, 5.0]) == []  # odd length


def test_clamp_to_pitch_keeps_points_inside() -> None:
    assert geo.clamp_to_pitch((-5.0, 100.0)) == (0.0, geo.PITCH_WIDTH)
    assert geo.clamp_to_pitch((60.0, 40.0)) == (60.0, 40.0)
