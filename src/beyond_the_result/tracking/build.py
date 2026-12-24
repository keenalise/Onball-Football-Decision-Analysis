"""Convert DFL/Sportec XML into a compact columnar store for the 3D viewer.

The XML is 330-400 MB per match and FrameSet-major (every frame for one
player, then the next player). The viewer needs the opposite: a short window of
*all* objects at a given moment, fetched quickly and repeatedly. This module
does that transposition once, offline, and writes:

``data/processed/tracking/<match>/frames.parquet``
    Long format, one row per (object, frame), sorted by frame. Row groups span
    ``ROW_GROUP_SECONDS`` of play so a window read touches few of them.
``data/processed/tracking/<match>/events.parquet``
    On-ball events, each aligned to the tracking frame nearest its timestamp.
``data/processed/tracking/<match>/meta.json``
    Teams, squads, shirt numbers, kit colours, pitch size, playing directions.

Nothing is written into ``data/external``. The XML is never modified.

Derived vs. recorded
--------------------
``x``, ``y``, ``z``, ``speed_kmh``, ``ball_possession`` and ``ball_status`` are
copied from the provider unchanged. ``heading`` is **derived** here from the
position series, because the provider's ``D`` field is not a heading (see
``sportec`` module docstring). It exists so player models can face the way they
are moving; no analysis uses it, and :data:`DERIVED_COLUMNS` records that.
"""

from __future__ import annotations

import json
import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq

from ..config import paths
from .schema import BALL_OBJECT_ID, MatchMeta
from .sportec import (
    PERIOD_BY_SECTION,
    MatchFiles,
    discover_matches,
    iter_object_tracks,
    read_events,
    read_match_meta,
)

log = logging.getLogger(__name__)

#: Columns computed by this module rather than read from the provider. Anything
#: here is presentation-only and must not be used as a model input.
DERIVED_COLUMNS = ("heading",)

#: Seconds of play per Parquet row group. At 25 Hz with ~23 tracked objects
#: that is ~17k rows per group: small enough that a 10-second window read
#: touches one or two groups, large enough that the file is not mostly
#: metadata.
ROW_GROUP_SECONDS = 30

#: Half-width, in frames, of the central difference used to derive heading.
#: 5 frames at 25 Hz is 0.2 s either side, which smooths tracking jitter
#: without lagging a turn noticeably.
_HEADING_HALF_WINDOW = 5

#: How far outside a period's tracked span an event may fall and still be
#: clamped to that period's boundary frame, in seconds. Covers the systematic
#: ~1 s gap between a half's kick-off event and its first tracking frame.
_BOUNDARY_TOLERANCE_S = 2.0

#: How far an event inside a period's span may sit from the nearest frame
#: before it is treated as unaligned, in seconds. At 25 Hz any genuinely
#: in-play event is within 0.02 s; a larger gap means a tracking dropout.
_EXACT_TOLERANCE_S = 0.5

#: Minimum displacement across the heading window, in metres. Below this the
#: direction of a near-stationary player is noise, so the previous heading is
#: carried forward instead.
_HEADING_MIN_DISPLACEMENT = 0.15

FRAMES_SCHEMA = pa.schema(
    [
        pa.field("period", pa.int8(), nullable=False),
        pa.field("frame", pa.int32(), nullable=False),
        pa.field("object_id", pa.string(), nullable=False),
        pa.field("team_id", pa.string(), nullable=False),
        pa.field("x", pa.float32(), nullable=False),
        pa.field("y", pa.float32(), nullable=False),
        pa.field("z", pa.float32(), nullable=True),
        pa.field("speed_kmh", pa.float32(), nullable=True),
        pa.field("heading", pa.float32(), nullable=True),
        pa.field("ball_possession", pa.int8(), nullable=True),
        pa.field("ball_status", pa.int8(), nullable=True),
    ]
)

#: Re-exported from `sportec` so both modules cannot drift apart.
_PERIOD_BY_SECTION = PERIOD_BY_SECTION


def derive_heading(
    x: np.ndarray,
    y: np.ndarray,
    half_window: int = _HEADING_HALF_WINDOW,
    min_displacement: float = _HEADING_MIN_DISPLACEMENT,
) -> np.ndarray:
    """Heading in radians from a position series, as ``atan2(dy, dx)``.

    Uses a central difference of ``2 * half_window`` frames. Where the player
    has moved less than ``min_displacement`` across that window the heading is
    held at its previous value, because the direction of a standing player is
    not recoverable from position. Leading frames before any movement are NaN.

    This is presentation data. It is derived, not recorded; see
    :data:`DERIVED_COLUMNS`.
    """
    n = x.size
    heading = np.full(n, np.nan, dtype=np.float32)
    if n <= 2 * half_window:
        return heading

    lo = slice(0, n - 2 * half_window)
    hi = slice(2 * half_window, n)
    dx = x[hi].astype(np.float64) - x[lo].astype(np.float64)
    dy = y[hi].astype(np.float64) - y[lo].astype(np.float64)
    moved = np.hypot(dx, dy) >= min_displacement

    centre = np.full(dx.size, np.nan)
    centre[moved] = np.arctan2(dy[moved], dx[moved])

    # Carry the last known heading forward across stationary stretches.
    known = ~np.isnan(centre)
    if known.any():
        idx = np.where(known, np.arange(centre.size), 0)
        np.maximum.accumulate(idx, out=idx)
        filled = centre[idx]
        filled[: int(np.argmax(known))] = np.nan
        heading[half_window : half_window + centre.size] = filled.astype(np.float32)
        heading[half_window + centre.size :] = filled[-1]
    return heading


def _track_to_arrays(track: Any) -> dict[str, np.ndarray]:
    n = len(track)
    period = _PERIOD_BY_SECTION.get(track.game_section)
    if period is None:
        raise ValueError(f"unknown GameSection {track.game_section!r}")
    is_ball = track.object_id == BALL_OBJECT_ID
    return {
        "period": np.full(n, period, dtype=np.int8),
        "frame": track.frames,
        "object_id": np.full(n, track.object_id, dtype=object),
        "team_id": np.full(n, track.team_id, dtype=object),
        "x": track.x,
        "y": track.y,
        "z": track.z if is_ball else np.full(n, np.nan, dtype=np.float32),
        "speed_kmh": track.speed_kmh,
        # The ball's heading is not useful (it is airborne, deflected and
        # instantaneous) and no ball model is oriented by it.
        "heading": (
            np.full(n, np.nan, dtype=np.float32)
            if is_ball
            else derive_heading(track.x, track.y)
        ),
        "ball_possession": (
            track.ball_possession if is_ball else np.full(n, -1, dtype=np.int8)
        ),
        "ball_status": track.ball_status if is_ball else np.full(n, -1, dtype=np.int8),
    }


def build_match(
    files: MatchFiles,
    out_dir: Path,
    *,
    overwrite: bool = False,
) -> dict[str, Any]:
    """Build the columnar store for one match. Returns a build manifest."""
    metadata_path, positions_path, events_path = files.resolved()

    out_dir.mkdir(parents=True, exist_ok=True)
    frames_path = out_dir / "frames.parquet"
    if frames_path.exists() and (out_dir / "meta.json").exists() and not overwrite:
        log.info("%s already built; pass overwrite=True to rebuild", frames_path)
        return json.loads((out_dir / "meta.json").read_text())["build"]

    meta = read_match_meta(metadata_path, events_path)

    # Pass 1: collect per-object arrays. Each FrameSet is released as soon as
    # it is converted, so peak memory is one half of one object plus the
    # accumulated columnar arrays (~100 MB for a full match).
    columns: dict[str, list[np.ndarray]] = {name: [] for name in FRAMES_SCHEMA.names}
    object_ids: set[str] = set()
    n_framesets = 0
    for track in iter_object_tracks(positions_path):
        arrays = _track_to_arrays(track)
        for name, values in arrays.items():
            columns[name].append(values)
        object_ids.add(track.object_id)
        n_framesets += 1

    if n_framesets == 0:
        raise ValueError(f"{files.match_id}: positions file contained no FrameSet")

    table = pa.table(
        {name: pa.array(np.concatenate(parts)) for name, parts in columns.items()},
        schema=FRAMES_SCHEMA,
    )
    # Sort by (period, frame) so a window read is contiguous, and so row-group
    # statistics on `frame` are tight enough to prune on.
    table = table.sort_by([("period", "ascending"), ("frame", "ascending")])

    # One FrameSet per object per half, so objects-on-pitch is roughly half
    # the FrameSet count. Sizing row groups by it keeps each group ~30 s wide.
    rows_per_group = int(ROW_GROUP_SECONDS * meta.frame_rate_hz * max(n_framesets // 2, 1))
    pq.write_table(
        table,
        frames_path,
        compression="zstd",
        row_group_size=rows_per_group,
        use_dictionary=["object_id", "team_id"],
    )

    events_rows = _events_table(files, meta, table)
    pq.write_table(events_rows, out_dir / "events.parquet", compression="zstd")

    manifest = {
        "match_id": meta.match_id,
        "source_files": {
            "metadata": str(files.metadata),
            "positions": str(files.positions),
            "events": str(files.events),
        },
        "n_framesets": n_framesets,
        "n_objects": len(object_ids),
        "n_rows": table.num_rows,
        "n_events": events_rows.num_rows,
        "n_events_aligned": int(
            sum(1 for a in events_rows.column("alignment").to_pylist() if a != "unaligned")
        ),
        "frame_rate_hz": meta.frame_rate_hz,
        "row_group_rows": rows_per_group,
        "derived_columns": list(DERIVED_COLUMNS),
        "frames_bytes": frames_path.stat().st_size,
        "periods": {
            str(p): _period_bounds(table, p) for p in sorted(set(table.column("period").to_pylist()))
        },
    }
    _write_meta(out_dir / "meta.json", meta, manifest)
    return manifest


def _period_bounds(table: pa.Table, period: int) -> dict[str, int]:
    mask = np.asarray(table.column("period").to_numpy()) == period
    frames = np.asarray(table.column("frame").to_numpy())[mask]
    return {"first_frame": int(frames.min()), "last_frame": int(frames.max())}


def _events_table(files: MatchFiles, meta: MatchMeta, frames: pa.Table) -> pa.Table:
    """Events with each one aligned to the nearest tracking frame.

    Only 25 of ~1500 events carry an explicit frame reference, so alignment is
    done on the timestamp. The ball's FrameSet gives the (frame -> time)
    mapping; because both files are in the same real time, matching is a
    nearest-neighbour search on the ball's frame timestamps per half.
    """
    _metadata_path, positions_path, events_path = files.resolved()
    events = read_events(events_path, meta.pitch)
    ball_clock = _ball_clock(positions_path)

    rows: list[dict[str, Any]] = []
    for event in events:
        frame = period = None
        how = "unaligned"
        if event.timestamp is not None:
            frame, period, how = _align(ball_clock, event.timestamp, event.period)
        rows.append(
            {
                "event_id": event.event_id,
                "kind": event.kind,
                "period": period,
                "frame": frame,
                "alignment": how,
                "timestamp": event.timestamp.isoformat() if event.timestamp else None,
                "team_id": event.team_id,
                "player_id": event.player_id,
                "recipient_id": event.recipient_id,
                "x": event.x,
                "y": event.y,
                "source_x": event.source_x,
                "source_y": event.source_y,
                "evaluation": event.evaluation,
            }
        )
    del frames  # alignment uses the ball clock, not the whole table
    return pa.Table.from_pylist(
        rows,
        schema=pa.schema(
            [
                pa.field("event_id", pa.string()),
                pa.field("kind", pa.string()),
                pa.field("period", pa.int8()),
                pa.field("frame", pa.int32()),
                pa.field("alignment", pa.string()),
                pa.field("timestamp", pa.string()),
                pa.field("team_id", pa.string()),
                pa.field("player_id", pa.string()),
                pa.field("recipient_id", pa.string()),
                pa.field("x", pa.float32()),
                pa.field("y", pa.float32()),
                pa.field("source_x", pa.float32()),
                pa.field("source_y", pa.float32()),
                pa.field("evaluation", pa.string()),
            ]
        ),
    )


def _ball_clock(positions_path: Path) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    """``{period: (frame_numbers, epoch_seconds)}`` taken from the ball's frames."""
    import xml.etree.ElementTree as ET
    from datetime import datetime

    clock: dict[int, tuple[list[int], list[float]]] = {}
    in_ball = False
    period = None
    context = ET.iterparse(positions_path, events=("start", "end"))
    for event, element in context:
        if event == "start" and element.tag == "FrameSet":
            in_ball = element.get("TeamId") == BALL_OBJECT_ID
            period = _PERIOD_BY_SECTION.get(element.get("GameSection", ""))
            if in_ball and period is not None:
                clock.setdefault(period, ([], []))
        elif event == "end" and element.tag == "Frame":
            if in_ball and period is not None:
                stamp = element.get("T")
                if stamp:
                    clock[period][0].append(int(element.get("N", 0)))
                    clock[period][1].append(datetime.fromisoformat(stamp).timestamp())
            element.clear()
        elif event == "end" and element.tag == "FrameSet":
            in_ball = False
            element.clear()
    return {
        p: (np.asarray(f, dtype=np.int32), np.asarray(t, dtype=np.float64))
        for p, (f, t) in clock.items()
    }


def _align(
    clock: dict[int, tuple[np.ndarray, np.ndarray]],
    when: Any,
    section: int | None = None,
) -> tuple[int | None, int | None, str]:
    """Align a timestamp to a tracking frame. Returns ``(frame, period, how)``.

    ``how`` is one of:

    ``"exact"``
        The timestamp falls inside a period's tracked span; ``frame`` is the
        nearest frame within it.
    ``"clamped"``
        The timestamp falls just outside a period's span, within
        ``_BOUNDARY_TOLERANCE_S``, and has been clamped to that period's first
        or last frame.
    ``"unaligned"``
        No period is close enough; ``frame`` and ``period`` are ``None``.

    The clamp exists because it is systematic, not incidental: the positions
    file for each half begins about a second *after* that half's kick-off
    event, so the two most important events in the match — the kick-offs —
    would otherwise both be discarded. Clamping is recorded in the output so
    nothing downstream can mistake a clamped frame for an observed one.

    ``section``, when the event names its own half, restricts the search to
    that period instead of letting a distant half win on raw time distance.
    """
    periods = [section] if section in clock else list(clock)
    target = when.timestamp()

    best: tuple[float, int, int, str] | None = None
    for period in periods:
        frame_numbers, times = clock[period]
        if times.size == 0:
            continue
        if target < times[0]:
            gap, frame, how = times[0] - target, int(frame_numbers[0]), "clamped"
        elif target > times[-1]:
            gap, frame, how = target - times[-1], int(frame_numbers[-1]), "clamped"
        else:
            idx = int(np.searchsorted(times, target).clip(0, times.size - 1))
            candidates = {max(idx - 1, 0), idx}
            frame_idx = min(candidates, key=lambda i: abs(times[i] - target))
            gap, frame, how = abs(times[frame_idx] - target), int(frame_numbers[frame_idx]), "exact"
        if best is None or gap < best[0]:
            best = (gap, frame, period, how)

    if best is None:
        return None, None, "unaligned"
    gap, frame, period, how = best
    tolerance = _BOUNDARY_TOLERANCE_S if how == "clamped" else _EXACT_TOLERANCE_S
    if gap > tolerance:
        return None, None, "unaligned"
    return frame, period, how


def _write_meta(path: Path, meta: MatchMeta, manifest: dict[str, Any]) -> None:
    payload = {
        "match": {
            "match_id": meta.match_id,
            "competition": meta.competition,
            "season": meta.season,
            "match_day": meta.match_day,
            "title": meta.title,
            "result": meta.result,
            "stadium": meta.stadium,
            "kickoff": meta.kickoff,
            "pitch": {"length": meta.pitch.length, "width": meta.pitch.width},
            "frame_rate_hz": meta.frame_rate_hz,
            "directions": meta.directions,
        },
        "teams": [
            {
                **{k: v for k, v in asdict(team).items() if k != "players"},
                "players": [asdict(p) for p in team.players],
            }
            for team in meta.teams
        ],
        "build": manifest,
    }
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False))


def tracking_dir(match_id: str) -> Path:
    """Output directory for a match, e.g. ``.../processed/tracking/J03WPY``."""
    return paths.processed / "tracking" / match_id


def build_all(
    source: Path | None = None,
    *,
    match_ids: list[str] | None = None,
    overwrite: bool = False,
) -> list[dict[str, Any]]:
    """Build every discovered match (or the named subset)."""
    matches = discover_matches(source or paths.dfl_idsse)
    selected = match_ids or list(matches)
    manifests = []
    for match_id in selected:
        if match_id not in matches:
            raise KeyError(f"unknown match {match_id!r}; available: {sorted(matches)}")
        log.info("building %s", match_id)
        manifests.append(build_match(matches[match_id], tracking_dir(match_id), overwrite=overwrite))
    return manifests


__all__ = [
    "DERIVED_COLUMNS",
    "FRAMES_SCHEMA",
    "ROW_GROUP_SECONDS",
    "build_all",
    "build_match",
    "derive_heading",
    "tracking_dir",
]
