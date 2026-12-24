"""Tests for the 3D match viewer.

The viewer's job is to show the provider's data and nothing else, so most of
these tests are about what it must *not* do: invent a position, invent an
identity, or present geometry as if it were model output.

The frontend is JavaScript and is not executed here. What is tested is the
contract it depends on -- the payload's shape and encoding, the files that must
be served, and the licence of the vendored library -- plus the Python that
assembles its arguments.
"""

from __future__ import annotations

import base64
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.tracking.build import tracking_dir

streamlit = pytest.importorskip("streamlit", reason="requires the `gui` extra")

from beyond_the_result.gui.pitch3d import component, context, payload  # noqa: E402

ROOT = Path(__file__).resolve().parent.parent
MATCH = "J03WPY"
BUILT = (tracking_dir(MATCH) / "frames.parquet").exists()
needs_built = pytest.mark.skipif(
    not BUILT, reason=f"run: uv run python scripts/build_tracking.py --match {MATCH}"
)


def _decode(segment, channel, n_objects):
    raw = np.frombuffer(base64.b64decode(segment.channels[channel]), dtype="<f4")
    return raw.reshape(n_objects, segment.n_samples)


# --------------------------------------------------------------------------- #
# Payload
# --------------------------------------------------------------------------- #
@needs_built
class TestSegment:
    @pytest.fixture(scope="class")
    @classmethod
    def frames_path(cls):
        return tracking_dir(MATCH) / "frames.parquet"

    def test_segment_covers_the_requested_window(self, frames_path):
        segment = payload.read_segment(frames_path, period=1, first_frame=10000, n_frames=250)
        assert segment.first_frame == 10000
        assert segment.last_frame <= 10249
        assert segment.n_samples == 125  # 250 frames at stride 2

    def test_stride_sets_the_transport_rate(self, frames_path):
        for stride, expected in [(1, 25.0), (2, 12.5), (5, 5.0)]:
            segment = payload.read_segment(
                frames_path, period=1, first_frame=10000, n_frames=100, stride=stride
            )
            assert segment.frame_rate_hz == expected

    def test_channels_decode_to_the_declared_grid(self, frames_path):
        segment = payload.read_segment(frames_path, period=1, first_frame=10000, n_frames=200)
        n = len(segment.object_ids)
        for channel in payload.CHANNELS:
            assert _decode(segment, channel, n).shape == (n, segment.n_samples)

    def test_ball_is_first_and_height_is_ball_only(self, frames_path):
        segment = payload.read_segment(frames_path, period=1, first_frame=10000, n_frames=200)
        assert segment.object_ids[0] == "BALL"
        z = np.frombuffer(base64.b64decode(segment.channels["z"]), dtype="<f4")
        assert z.size == segment.n_samples  # one row, not one per object
        assert np.isfinite(z).any()

    def test_object_order_is_stable_across_segments(self, frames_path):
        """The frontend keys models by row, so a reorder would swap two shirts."""
        a = payload.read_segment(frames_path, period=1, first_frame=10000, n_frames=200)
        b = payload.read_segment(frames_path, period=1, first_frame=12000, n_frames=200)
        assert a.object_ids == b.object_ids

    def test_decoded_positions_match_the_store(self, frames_path):
        """The payload must carry the provider's numbers, not an approximation."""
        segment = payload.read_segment(
            frames_path, period=1, first_frame=10000, n_frames=100, stride=2
        )
        x = _decode(segment, "x", len(segment.object_ids))
        stored = pd.read_parquet(
            frames_path, filters=[("period", "=", 1), ("frame", "=", 10050)]
        ).set_index("object_id")
        sample = (10050 - segment.first_frame) // segment.stride
        for row, object_id in enumerate(segment.object_ids):
            assert x[row, sample] == pytest.approx(stored.loc[object_id, "x"], abs=1e-4)

    def test_rejects_a_nonsense_window(self, frames_path):
        with pytest.raises(ValueError):
            payload.read_segment(frames_path, period=1, first_frame=10000, n_frames=0)
        with pytest.raises(ValueError):
            payload.read_segment(frames_path, period=1, first_frame=10000, n_frames=10, stride=0)

    def test_missing_window_raises_rather_than_returning_empty(self, frames_path):
        with pytest.raises(LookupError):
            payload.read_segment(frames_path, period=1, first_frame=10**9, n_frames=100)


@needs_built
class TestIdentities:
    @pytest.fixture(scope="class")
    @classmethod
    def meta(cls):
        return payload.load_meta(tracking_dir(MATCH))

    def test_every_described_player_has_a_recorded_shirt_number(self, meta):
        described = payload.describe_players(meta)
        assert described
        assert all(p["shirtNumber"] is not None for p in described.values())

    def test_kits_come_from_the_provider(self, meta):
        teams = payload.describe_teams(meta)
        recorded = {t["shirt_colour"] for t in meta["teams"]}
        assert {t["shirt"] for t in teams} == recorded

    def test_socks_are_flagged_as_derived(self, meta):
        """Socks are the one kit element the provider does not record."""
        for team in payload.describe_teams(meta):
            assert team["socksAreDerived"] is True
            assert team["socks"] == team["shirt"]


class TestKitContrast:
    def test_identical_colours_have_contrast_one(self):
        assert payload.kit_contrast("#808080", "#808080") == pytest.approx(1.0)

    def test_black_against_white_is_maximal(self):
        assert payload.kit_contrast("#000000", "#ffffff") == pytest.approx(21.0, abs=0.01)

    def test_rejects_a_malformed_colour(self):
        with pytest.raises(ValueError):
            payload.relative_luminance("not-a-colour")


# --------------------------------------------------------------------------- #
# Tactical context
# --------------------------------------------------------------------------- #
class TestMoment:
    @staticmethod
    def _snapshot():
        """A carrier at the origin, two teammates, one opponent in one lane."""
        return pd.DataFrame(
            [
                {"object_id": "carrier", "team_id": "A", "x": 0.0, "y": 0.0},
                {"object_id": "mate_clear", "team_id": "A", "x": 20.0, "y": 0.0},
                {"object_id": "mate_blocked", "team_id": "A", "x": 0.0, "y": 20.0},
                {"object_id": "blocker", "team_id": "B", "x": 0.3, "y": 10.0},
                {"object_id": "far_foe", "team_id": "B", "x": -40.0, "y": -30.0},
                {"object_id": "BALL", "team_id": "BALL", "x": 0.0, "y": 0.0},
            ]
        )

    def _moment(self, **kwargs):
        defaults = dict(
            period=1,
            frame=100,
            carrier_id="carrier",
            carrier_team="A",
            recipient_id="mate_clear",
            evaluation="successfullyCompleted",
            kind="Play",
        )
        return context.describe_moment(self._snapshot(), **{**defaults, **kwargs})

    def test_splits_teammates_from_opponents(self):
        moment = self._moment()
        assert set(moment.teammates) == {"mate_clear", "mate_blocked"}
        assert set(moment.opponents) == {"blocker", "far_foe"}

    def test_ball_is_not_a_player(self):
        moment = self._moment()
        assert "BALL" not in moment.teammates + moment.opponents

    def test_counts_opponents_in_the_lane(self):
        moment = self._moment()
        assert moment.lane_opponents["mate_blocked"] == 1
        assert moment.lane_opponents["mate_clear"] == 0

    def test_nearest_opponent_is_a_real_distance(self):
        moment = self._moment()
        assert moment.nearest_opponent_m == pytest.approx(10.0, abs=0.05)

    def test_model_output_is_never_claimed(self):
        """The viewer must not imply a scored option where none exists."""
        moment = self._moment()
        assert moment.model_available is False
        overlays = moment.to_overlays()
        assert all(line["source"] != "model" for line in overlays["lines"])
        assert all("model" not in item["label"].lower() for item in overlays["legend"])

    def test_the_played_pass_is_labelled_as_observed(self):
        overlays = self._moment().to_overlays()
        observed = [line for line in overlays["lines"] if line["source"] == "observed"]
        assert len(observed) == 1
        assert observed[0]["toId"] == "mate_clear"

    def test_the_recipient_is_not_also_drawn_as_an_option(self):
        overlays = self._moment().to_overlays()
        assert "mate_clear" not in overlays["options"]
        assert "mate_blocked" in overlays["options"]

    def test_an_untracked_carrier_yields_an_empty_moment(self):
        """A missing carrier must not silently become someone else."""
        moment = self._moment(carrier_id="nobody")
        assert moment.teammates == []
        assert moment.nearest_opponent_m is None
        assert moment.to_overlays()["ballCarrier"] == "nobody"

    def test_context_table_orders_by_congestion(self):
        table = context.context_table(self._moment(), {})
        assert list(table.teammate) == ["mate_clear", "mate_blocked"]
        assert table.received.tolist() == [True, False]

    def test_lane_width_is_the_metric_equivalent_of_the_model_feature(self):
        """A unit mismatch here would silently widen the corridor by ~15%."""
        assert pytest.approx(2.55, abs=0.01) == context.LANE_HALF_WIDTH_M


# --------------------------------------------------------------------------- #
# What is served to the browser
# --------------------------------------------------------------------------- #
class TestFrontend:
    def test_every_module_the_page_imports_is_present(self):
        served = {p.name for p in component.frontend_files()}
        for required in (
            "index.html",
            "main.js",
            "viewer.js",
            "pitch.js",
            "player.js",
            "overlays.js",
            "streamlit-bridge.js",
            "viewer.css",
            "three.module.js",
            "OrbitControls.js",
        ):
            assert required in served, required

    def test_three_js_licence_is_vendored(self):
        """An external asset's licence must be checked, not assumed."""
        licence = next(p for p in component.frontend_files() if p.name == "three.LICENSE")
        text = licence.read_text()
        assert "MIT License" in text
        assert "three.js authors" in text

    def test_there_is_no_build_step(self):
        """The component is static files on purpose; no npm toolchain."""
        names = {p.name for p in component.frontend_files()}
        assert not {"package.json", "package-lock.json", "webpack.config.js"} & names

    def test_player_models_are_not_flat_markers(self):
        """The brief rules out circles and dots standing in for players."""
        source = (
            next(p for p in component.frontend_files() if p.name == "player.js")
        ).read_text()
        for part in ("head", "torso", "upperArm", "thigh", "shin", "sock", "boot"):
            assert part in source, part

    def test_the_handedness_flip_happens_in_exactly_one_place(self):
        """Two places converting to world space is how a mirrored pitch happens."""
        frontend = {p.name: p.read_text() for p in component.frontend_files() if p.suffix == ".js"}
        definitions = [name for name, text in frontend.items() if "export function pitchToWorld" in text]
        assert definitions == ["pitch.js"]


@needs_built
class TestBuildMeta:
    def test_assembles_what_the_frontend_needs(self):
        meta = payload.load_meta(tracking_dir(MATCH))
        view = component.build_meta(meta, period_bounds=meta["build"]["periods"])
        assert view["pitch"] == {"length": 105.0, "width": 68.0}
        assert set(view["periodStart"]) == set(view["periodEnd"])
        assert len(view["possessionTeams"]) == 2
        assert view["players"]

    def test_an_override_replaces_only_the_named_team(self):
        meta = payload.load_meta(tracking_dir(MATCH))
        teams = payload.describe_teams(meta)
        target = teams[0]["teamId"]
        view = component.build_meta(
            meta, period_bounds=meta["build"]["periods"], kit_overrides={target: "#123456"}
        )
        assert view["kits"][target]["shirt"] == "#123456"
        assert view["kits"][target]["overridden"] is True
        other = teams[1]["teamId"]
        assert view["kits"][other]["shirt"] == teams[1]["shirt"]
        assert "overridden" not in view["kits"][other]


# --------------------------------------------------------------------------- #
# The page
# --------------------------------------------------------------------------- #
class TestPage:
    def test_page_runs(self):
        from streamlit.testing.v1 import AppTest

        app = AppTest.from_file(str(ROOT / "app" / "pages" / "6_Match_3D.py"), default_timeout=120)
        app.run()
        assert not app.exception, app.exception

    def test_page_holds_no_modelling_code(self):
        """The viewer reads what the pipeline wrote; it must not compute."""
        source = (ROOT / "app" / "pages" / "6_Match_3D.py").read_text()
        for forbidden in ("torch", ".fit(", ".predict(", "train_"):
            assert forbidden not in source, forbidden

    def test_page_states_why_there_is_no_decision_quality_overlay(self):
        """An absent capability must be visible, not quietly omitted."""
        source = (ROOT / "app" / "pages" / "6_Match_3D.py").read_text()
        assert "cross-domain" in source
        assert "StatsBomb 360" in source


def test_manifest_is_json_serialisable():
    """`meta.json` is read by both Python and the browser."""
    if not BUILT:
        pytest.skip("match not built")
    text = (tracking_dir(MATCH) / "meta.json").read_text()
    assert json.loads(text)["build"]["derived_columns"] == ["heading"]
