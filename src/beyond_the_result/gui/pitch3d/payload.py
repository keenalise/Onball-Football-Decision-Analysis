"""Build the data payload the 3D viewer renders.

Pure Python: no Streamlit, no Three.js, no rendering. Everything here is a
function from the on-disk tracking store to a JSON-serialisable dict, so it can
be tested without a browser.

Transport
---------
A segment of tracking is a dense ``(n_objects, n_samples)`` grid per channel.
Sent as JSON numbers that would be roughly six bytes per value; sent as
base64-encoded little-endian ``float32`` it is four bytes per value before
base64's 4/3 overhead, and it decodes in the browser with a single
``Float32Array`` view. Two minutes of play at 12.5 Hz for 23 objects is about
350 kB that way, which is one payload rather than a rerun per frame.

Sampling
--------
The store holds every 25 Hz frame and is never altered. ``stride`` subsamples
it *for transport only*; the viewer interpolates between the samples it
receives to animate at display rate. The brief's constraint applies directly:
interpolation improves presentation and must not become the data. Any figure or
statistic in this project reads the store, not this payload.
"""

from __future__ import annotations

import base64
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

from ...tracking.schema import BALL_OBJECT_ID

#: Channels carried for every tracked object. ``x``/``y`` are required; the
#: rest are optional and absent-safe in the frontend.
CHANNELS = ("x", "y", "heading", "speed_kmh")

#: Carried for the ball alone. Players have no recorded height, so sending a
#: column of NaN for all 22 of them would be a fifth of the payload saying
#: nothing.
BALL_CHANNELS = ("z",)

#: Default transport sample rate, in hertz. At 12.5 Hz a sprinting player moves
#: under 0.8 m between samples, which interpolates smoothly; halving the rate
#: halves the payload.
DEFAULT_TRANSPORT_HZ = 12.5

#: Default segment length in seconds. Long enough that playback runs for a
#: while without a rerun, short enough that the payload stays small.
DEFAULT_SEGMENT_SECONDS = 120


def _b64(array: np.ndarray, dtype: str) -> str:
    return base64.b64encode(np.ascontiguousarray(array, dtype=dtype).tobytes()).decode("ascii")


@dataclass(frozen=True)
class Segment:
    """One contiguous window of tracking, ready to send to the frontend."""

    period: int
    first_frame: int
    last_frame: int
    stride: int
    frame_rate_hz: float
    object_ids: list[str]
    team_ids: list[str]
    channels: dict[str, str]  # channel -> base64 float32, object-major
    ball_possession: str  # base64 int8, one per sample
    ball_status: str  # base64 int8, one per sample
    n_samples: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "period": self.period,
            "firstFrame": self.first_frame,
            "lastFrame": self.last_frame,
            "stride": self.stride,
            "frameRateHz": self.frame_rate_hz,
            "objectIds": self.object_ids,
            "teamIds": self.team_ids,
            "channels": self.channels,
            "ballPossession": self.ball_possession,
            "ballStatus": self.ball_status,
            "nSamples": self.n_samples,
        }


def read_segment(
    frames_path: Path,
    *,
    period: int,
    first_frame: int,
    n_frames: int,
    stride: int = 2,
) -> Segment:
    """Read ``n_frames`` of ``period`` starting at ``first_frame``.

    ``stride`` subsamples for transport (``2`` -> 12.5 Hz from a 25 Hz store).
    Objects absent from a sample get NaN, which the frontend renders as "not
    tracked" rather than as a position.
    """
    if stride < 1:
        raise ValueError(f"stride must be >= 1, got {stride}")
    if n_frames < 1:
        raise ValueError(f"n_frames must be >= 1, got {n_frames}")

    last_frame = first_frame + n_frames - 1
    table = pq.read_table(
        frames_path,
        filters=[
            ("period", "=", period),
            ("frame", ">=", first_frame),
            ("frame", "<=", last_frame),
        ],
        columns=[
            "frame",
            "object_id",
            "team_id",
            "ball_possession",
            "ball_status",
            *CHANNELS,
            *BALL_CHANNELS,
        ],
    )
    if table.num_rows == 0:
        raise LookupError(f"no frames for period {period} at {first_frame}-{last_frame}")

    wanted = np.arange(first_frame, last_frame + 1, stride, dtype=np.int64)
    if stride > 1:
        table = table.filter(pc.is_in(table.column("frame"), value_set=pa.array(wanted)))
        if table.num_rows == 0:
            raise LookupError(f"no frames on the stride-{stride} grid in {first_frame}-{last_frame}")
    frame_values = table.column("frame").to_numpy()

    # Dense (object, sample) grid. The DFL store has 23 objects in every frame,
    # but building the grid explicitly means a provider that drops an object
    # mid-match produces a gap rather than a shifted series.
    sample_index = ((frame_values - first_frame) // stride).astype(np.int64)
    object_values = table.column("object_id").to_pylist()
    object_ids = _ordered_objects(table)
    row_of = {oid: i for i, oid in enumerate(object_ids)}
    object_index = np.fromiter((row_of[o] for o in object_values), dtype=np.int64, count=len(object_values))

    n_samples = int(wanted.size)
    n_objects = len(object_ids)
    flat = object_index * n_samples + sample_index

    channels: dict[str, str] = {}
    for channel in CHANNELS:
        grid = np.full(n_objects * n_samples, np.nan, dtype=np.float32)
        values = table.column(channel).to_numpy(zero_copy_only=False).astype(np.float32)
        grid[flat] = values
        channels[channel] = _b64(grid, "<f4")

    ball_rows = np.asarray(object_values) == BALL_OBJECT_ID
    possession = np.full(n_samples, -1, dtype=np.int8)
    status = np.full(n_samples, -1, dtype=np.int8)
    for channel in BALL_CHANNELS:
        row = np.full(n_samples, np.nan, dtype=np.float32)
        if ball_rows.any():
            row[sample_index[ball_rows]] = (
                table.column(channel).to_numpy(zero_copy_only=False)[ball_rows]
            )
        channels[channel] = _b64(row, "<f4")
    if ball_rows.any():
        possession[sample_index[ball_rows]] = (
            table.column("ball_possession").to_numpy(zero_copy_only=False)[ball_rows]
        )
        status[sample_index[ball_rows]] = (
            table.column("ball_status").to_numpy(zero_copy_only=False)[ball_rows]
        )

    team_of = dict(zip(object_values, table.column("team_id").to_pylist(), strict=True))
    return Segment(
        period=period,
        first_frame=first_frame,
        last_frame=int(frame_values.max()),
        stride=stride,
        frame_rate_hz=25.0 / stride,
        object_ids=object_ids,
        team_ids=[team_of[o] for o in object_ids],
        channels=channels,
        ball_possession=_b64(possession, "<i1"),
        ball_status=_b64(status, "<i1"),
        n_samples=n_samples,
    )


def _ordered_objects(table: Any) -> list[str]:
    """Object ids with the ball first, then players sorted for a stable order.

    A stable order matters because the frontend keys its player models by row
    index; reordering between segments would swap two players' shirts.
    """
    unique = sorted(set(table.column("object_id").to_pylist()))
    ball = [o for o in unique if o == BALL_OBJECT_ID]
    return ball + [o for o in unique if o != BALL_OBJECT_ID]


def load_meta(match_dir: Path) -> dict[str, Any]:
    """Read a built match's ``meta.json``."""
    return json.loads((match_dir / "meta.json").read_text())


def describe_teams(meta: dict[str, Any]) -> list[dict[str, Any]]:
    """Team kit description for the frontend, straight from the provider.

    ``shirt``, ``shorts`` and ``number`` are the colours the DFL recorded for
    this fixture (``PlayerShirtMainColor`` and friends). Socks are not recorded
    separately by the provider, so they take the shirt colour -- stated here
    rather than implied, because it is the one kit element that is a choice.
    """
    return [
        {
            "teamId": team["team_id"],
            "name": team["name"],
            "role": team["role"],
            "shirt": team["shirt_colour"],
            "shorts": team["shorts_colour"],
            "socks": team["shirt_colour"],
            "number": team["number_colour"],
            "formation": team.get("formation"),
            "socksAreDerived": True,
        }
        for team in meta["teams"]
    ]


def describe_players(meta: dict[str, Any]) -> dict[str, dict[str, Any]]:
    """``{person_id: identity}`` for every squad member, as recorded."""
    return {
        player["person_id"]: {
            "shirtNumber": player["shirt_number"],
            "name": player["short_name"] or f"{player['first_name']} {player['last_name']}".strip(),
            "fullName": f"{player['first_name']} {player['last_name']}".strip(),
            "teamId": team["team_id"],
            "position": player["playing_position"],
            "starting": player["starting"],
        }
        for team in meta["teams"]
        for player in team["players"]
    }


def relative_luminance(hex_colour: str) -> float:
    """WCAG relative luminance of ``#rrggbb``."""
    raw = hex_colour.lstrip("#")
    if len(raw) != 6:
        raise ValueError(f"expected #rrggbb, got {hex_colour!r}")
    channels = []
    for i in range(0, 6, 2):
        c = int(raw[i : i + 2], 16) / 255.0
        channels.append(c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4)
    r, g, b = channels
    return 0.2126 * r + 0.7152 * g + 0.0722 * b


def kit_contrast(first: str, second: str) -> float:
    """WCAG contrast ratio between two kit colours, 1.0 (same) to 21.0."""
    a, b = relative_luminance(first), relative_luminance(second)
    lighter, darker = max(a, b), min(a, b)
    return (lighter + 0.05) / (darker + 0.05)


#: Below this contrast ratio the two recorded kits are hard to tell apart on
#: screen. Real fixtures do produce such pairs (1. FC Koln's near-white against
#: Bayern's near-black is fine; two mid-tones are not), so the interface warns
#: and offers an override rather than silently repainting the data.
MIN_KIT_CONTRAST = 1.6


__all__ = [
    "BALL_CHANNELS",
    "CHANNELS",
    "DEFAULT_SEGMENT_SECONDS",
    "DEFAULT_TRANSPORT_HZ",
    "MIN_KIT_CONTRAST",
    "Segment",
    "describe_players",
    "describe_teams",
    "kit_contrast",
    "load_meta",
    "read_segment",
    "relative_luminance",
]
