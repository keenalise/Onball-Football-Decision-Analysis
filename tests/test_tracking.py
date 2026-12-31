"""Tests for the tracking-data layer.

Two concerns dominate here, and they are different in kind:

1. **The coordinate contract.** A wrong transform does not crash; it renders a
   plausible picture of the wrong thing. These tests are pure and always run.
2. **The provider's actual files.** Claims about what the DFL data contains
   (shirt numbers, a centred origin, 25 Hz, a ball with height) are assertions
   about bytes on disk, so they are tested against the bytes, and skipped when
   the dataset is absent rather than mocked into passing.
"""

from __future__ import annotations

import json
import math

import numpy as np
import pytest

from beyond_the_result.config import paths
from beyond_the_result.tracking import sportec
from beyond_the_result.tracking.build import derive_heading, tracking_dir
from beyond_the_result.tracking.schema import (
    DFL_PITCH,
    STATSBOMB_LENGTH,
    STATSBOMB_WIDTH,
    PitchFrame,
)

pytestmark = pytest.mark.filterwarnings("ignore::DeprecationWarning")

DFL_AVAILABLE = paths.dfl_idsse.exists() and any(paths.dfl_idsse.glob("DFL_02_01_*.xml"))
needs_dfl = pytest.mark.skipif(not DFL_AVAILABLE, reason="DFL/IDSSE dataset not downloaded")


# --------------------------------------------------------------------------- #
# Coordinate contract
# --------------------------------------------------------------------------- #
class TestPitchFrame:
    def test_dfl_event_centre_maps_to_origin(self):
        """A kick-off is recorded at (52.50, 34.00) on a 105x68 pitch."""
        assert DFL_PITCH.from_dfl_event(52.5, 34.0) == pytest.approx((0.0, 0.0))

    def test_dfl_event_corners(self):
        assert DFL_PITCH.from_dfl_event(0.0, 0.0) == pytest.approx((-52.5, -34.0))
        assert DFL_PITCH.from_dfl_event(105.0, 68.0) == pytest.approx((52.5, 34.0))

    def test_dfl_tracking_is_already_canonical(self):
        for x, y in [(0.0, 0.0), (-52.5, 34.0), (12.3, -4.5)]:
            assert DFL_PITCH.from_dfl_tracking(x, y) == (x, y)

    def test_statsbomb_centre_maps_to_origin(self):
        centre = DFL_PITCH.from_statsbomb(STATSBOMB_LENGTH / 2, STATSBOMB_WIDTH / 2)
        assert centre == pytest.approx((0.0, 0.0))

    def test_statsbomb_y_axis_is_flipped(self):
        """StatsBomb y increases downwards; the canonical frame's increases up.

        Without the flip every freeze frame renders mirrored about the halfway
        line's long axis, which looks entirely normal and is entirely wrong.
        """
        top_of_statsbomb = DFL_PITCH.from_statsbomb(60.0, 0.0)
        bottom_of_statsbomb = DFL_PITCH.from_statsbomb(60.0, STATSBOMB_WIDTH)
        assert top_of_statsbomb[1] == pytest.approx(DFL_PITCH.half_width)
        assert bottom_of_statsbomb[1] == pytest.approx(-DFL_PITCH.half_width)

    def test_statsbomb_rescales_to_the_pitch(self):
        narrow = PitchFrame(100.0, 60.0)
        x, y = narrow.from_statsbomb(STATSBOMB_LENGTH, 0.0)
        assert (x, y) == pytest.approx((50.0, 30.0))

    def test_round_trip_is_not_assumed(self):
        """The three sources must not be silently interchangeable."""
        assert DFL_PITCH.from_dfl_event(60.0, 40.0) != DFL_PITCH.from_statsbomb(60.0, 40.0)


# --------------------------------------------------------------------------- #
# Derived heading
# --------------------------------------------------------------------------- #
class TestDeriveHeading:
    def test_straight_line_along_x(self):
        x = np.arange(0, 40, 0.5, dtype=np.float32)
        y = np.zeros_like(x)
        heading = derive_heading(x, y)
        assert np.nanmedian(heading) == pytest.approx(0.0, abs=1e-5)

    def test_straight_line_along_negative_y(self):
        y = np.arange(0, -40, -0.5, dtype=np.float32)
        x = np.zeros_like(y)
        heading = derive_heading(x, y)
        assert np.nanmedian(heading) == pytest.approx(-math.pi / 2, abs=1e-5)

    def test_stationary_player_has_no_heading(self):
        """A standing player's direction is not recoverable, so it is NaN, not 0.

        Zero would point every stationary player at the right-hand goal, which
        reads as a deliberate stance rather than absent information.
        """
        x = np.full(200, 10.0, dtype=np.float32)
        y = np.full(200, -5.0, dtype=np.float32)
        assert np.isnan(derive_heading(x, y)).all()

    def test_heading_is_held_through_a_pause(self):
        moving = np.arange(0, 10, 0.5, dtype=np.float32)
        x = np.concatenate([moving, np.full(40, moving[-1], dtype=np.float32)])
        y = np.zeros_like(x)
        heading = derive_heading(x, y)
        assert heading[-1] == pytest.approx(0.0, abs=1e-5)
        assert not np.isnan(heading[-1])

    def test_short_series_returns_all_nan(self):
        assert np.isnan(derive_heading(np.zeros(4, np.float32), np.zeros(4, np.float32))).all()

    def test_output_length_matches_input(self):
        for n in (0, 1, 11, 50, 501):
            out = derive_heading(np.zeros(n, np.float32), np.zeros(n, np.float32))
            assert out.size == n


# --------------------------------------------------------------------------- #
# The provider's files
# --------------------------------------------------------------------------- #
@needs_dfl
class TestSportecFiles:
    def test_discovers_seven_complete_matches(self):
        matches = sportec.discover_matches(paths.dfl_idsse)
        assert len(matches) == 7
        assert all(m.complete for m in matches.values())

    def test_every_squad_member_has_a_shirt_number(self):
        """The viewer shows real shirt numbers, so they must really be there."""
        for files in sportec.discover_matches(paths.dfl_idsse).values():
            meta = sportec.read_match_meta(files.metadata)
            players = [p for team in meta.teams for p in team.players]
            assert players, meta.match_id
            missing = [p.display_name for p in players if p.shirt_number is None]
            assert not missing, f"{meta.match_id}: {missing}"

    def test_kit_colours_are_present_and_differ_between_teams(self):
        for files in sportec.discover_matches(paths.dfl_idsse).values():
            meta = sportec.read_match_meta(files.metadata)
            colours = {t.shirt_colour for t in meta.teams}
            assert all(c.startswith("#") for c in colours), meta.match_id
            assert len(colours) == 2, f"{meta.match_id}: both teams recorded {colours}"

    def test_pitch_is_read_from_the_file_not_assumed(self):
        files = next(iter(sportec.discover_matches(paths.dfl_idsse).values()))
        meta = sportec.read_match_meta(files.metadata)
        assert (meta.pitch.length, meta.pitch.width) == (105.0, 68.0)

    def test_playing_directions_swap_at_half_time(self):
        """Both halves must be recorded, and they must be mirror images."""
        for files in sportec.discover_matches(paths.dfl_idsse).values():
            directions = sportec.read_playing_directions(files.events)
            assert set(directions) == {"firstHalf", "secondHalf"}, files.match_id
            first, second = directions["firstHalf"], directions["secondHalf"]
            assert first["left"] == second["right"], files.match_id
            assert first["right"] == second["left"], files.match_id

    def test_events_place_the_kick_off_on_the_centre_spot(self):
        files = sportec.discover_matches(paths.dfl_idsse)["J03WPY"]
        meta = sportec.read_match_meta(files.metadata)
        events = sportec.read_events(files.events, meta.pitch)
        kick_offs = [e for e in events if e.kind.startswith("KickOff")]
        assert kick_offs
        for event in kick_offs:
            assert (event.x, event.y) == pytest.approx((0.0, 0.0), abs=0.01)

    def test_resolved_raises_with_a_useful_message(self):
        incomplete = sportec.MatchFiles(match_id="NOPE")
        with pytest.raises(FileNotFoundError, match="NOPE: missing metadata, positions, events"):
            incomplete.resolved()

    @pytest.mark.slow
    def test_speed_is_kilometres_per_hour(self):
        """`S` is km/h, not m/s. Asserted because the project reports speeds.

        Compared against a central finite difference of the provider's own
        positions over a full half of one player.
        """
        files = sportec.discover_matches(paths.dfl_idsse)["J03WPY"]
        track = next(
            t
            for t in sportec.iter_object_tracks(files.positions)
            if t.object_id != "BALL" and t.game_section == "firstHalf"
        )
        step = 10
        dx = track.x[step:].astype(float) - track.x[:-step].astype(float)
        dy = track.y[step:].astype(float) - track.y[:-step].astype(float)
        metres_per_second = np.hypot(dx, dy) / (step / 25.0)
        moving = metres_per_second > 1.0
        ratio = np.median(track.speed_kmh[: -step][moving] / metres_per_second[moving])
        assert ratio == pytest.approx(3.6, rel=0.05)


# --------------------------------------------------------------------------- #
# The built store
# --------------------------------------------------------------------------- #
BUILT = (tracking_dir("J03WPY") / "frames.parquet").exists()
needs_built = pytest.mark.skipif(
    not BUILT, reason="run: uv run python scripts/build_tracking.py --match J03WPY"
)


@needs_built
class TestBuiltStore:
    @pytest.fixture(scope="class")
    @classmethod
    def frames(cls):
        import pyarrow.parquet as pq

        return pq.read_table(tracking_dir("J03WPY") / "frames.parquet").to_pandas()

    @pytest.fixture(scope="class")
    @classmethod
    def meta(cls):
        return json.loads((tracking_dir("J03WPY") / "meta.json").read_text())

    def test_every_frame_holds_twenty_two_players_and_a_ball(self, frames):
        """Substitutions must not leave a frame short or double-count a shirt."""
        per_frame = frames.groupby(["period", "frame"]).size()
        assert per_frame.min() == per_frame.max() == 23

    def test_positions_stay_near_the_pitch(self, frames, meta):
        pitch = meta["match"]["pitch"]
        # Players and the ball legitimately leave the pitch; 15 m of margin
        # catches a broken transform without rejecting a throw-in.
        assert frames.x.abs().max() < pitch["length"] / 2 + 15
        assert frames.y.abs().max() < pitch["width"] / 2 + 15

    def test_only_the_ball_has_height(self, frames):
        ball = frames[frames.object_id == "BALL"]
        players = frames[frames.object_id != "BALL"]
        assert ball.z.notna().all()
        assert ball.z.max() > 1.0
        assert players.z.isna().all()

    def test_ball_possession_is_only_set_on_the_ball(self, frames):
        ball = frames[frames.object_id == "BALL"]
        players = frames[frames.object_id != "BALL"]
        assert set(ball.ball_possession.unique()) <= {1, 2}
        assert set(players.ball_possession.unique()) == {-1}

    def test_sample_rate_is_twenty_five_hertz(self, frames, meta):
        assert meta["match"]["frame_rate_hz"] == 25.0
        ball = frames[(frames.object_id == "BALL") & (frames.period == 1)]
        assert np.diff(np.sort(ball.frame.unique())).max() == 1

    def test_teams_defend_the_ends_the_metadata_declares(self, frames, meta):
        """The strongest single check that the whole chain is consistent.

        At each kick-off the two teams are in their own halves. If the tracking
        origin, the event transform or the direction metadata disagreed, the
        sides would come out swapped — and a swapped replay looks completely
        normal.
        """
        import pyarrow.parquet as pq

        events = pq.read_table(tracking_dir("J03WPY") / "events.parquet").to_pandas()
        kick_offs = events[events.kind.str.startswith("KickOff")]
        assert len(kick_offs) >= 2

        section_of = {1: "firstHalf", 2: "secondHalf"}
        checked = 0
        for _, kick_off in kick_offs.iterrows():
            directions = meta["match"]["directions"].get(section_of[int(kick_off.period)])
            if not directions:
                continue
            on_pitch = frames[
                (frames.period == kick_off.period)
                & (frames.frame == kick_off.frame)
                & (frames.object_id != "BALL")
            ]
            means = on_pitch.groupby("team_id").x.mean()
            assert means[directions["left"]] < 0 < means[directions["right"]]
            checked += 1
        assert checked >= 2

    def test_events_record_how_they_were_aligned(self, meta):
        import pyarrow.parquet as pq

        events = pq.read_table(tracking_dir("J03WPY") / "events.parquet").to_pandas()
        assert set(events.alignment.unique()) <= {"exact", "clamped", "unaligned"}
        # Only the two half-start kick-offs should need clamping: tracking
        # begins about a second after each half's kick-off event.
        assert (events.alignment == "clamped").sum() <= 2
        assert (events.alignment == "exact").mean() > 0.95

    def test_derived_columns_are_declared(self, meta):
        """Anything computed rather than recorded must say so in the manifest."""
        assert meta["build"]["derived_columns"] == ["heading"]
