"""Reading StatsBomb open event and 360 freeze-frame data.

Everything here is **read-only** and **streaming**: matches are yielded one at a
time rather than concatenated, so a 425-match pass never holds more than one
match in memory. The full corpus is ~4.3 GB on disk and would not fit comfortably
otherwise.

Known upstream defects are handled here, never by editing the raw files:

* ``three-sixty/3845506.json`` is malformed in StatsBomb's own repository - a run
  of whitespace has overwritten part of the JSON. Re-downloading reproduces
  identical bytes. :func:`load_frames` raises :class:`CorruptFrameFileError` for it.
* African Cup of Nations 2023 advertises 360 coverage but ships a single frame.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beyond_the_result.config import paths

#: SPADL-equivalent on-ball action types in StatsBomb's event vocabulary.
ON_BALL_TYPES: frozenset[str] = frozenset({"Pass", "Carry", "Shot", "Dribble"})

#: Competition-seasons to exclude from the working corpus, with the reason.
EXCLUDED_COMPETITIONS: dict[str, str] = {
    "African Cup of Nations 2023": "advertises 360 coverage but contains 1 frame",
}


class StatsBombDataError(RuntimeError):
    """Base class for problems with the StatsBomb corpus on disk."""


class DatasetNotDownloadedError(StatsBombDataError):
    """The corpus directory is missing or empty."""


class CorruptFrameFileError(StatsBombDataError):
    """A 360 file could not be parsed. Known upstream defect - exclude, never repair."""


@dataclass(frozen=True)
class MatchRef:
    """One match in the downloaded corpus, from ``match_inventory.json``."""

    match_id: str
    competition: str
    season: str
    gender: str
    date: str | None = None
    home: str | None = None
    away: str | None = None

    @property
    def competition_season(self) -> str:
        return f"{self.competition} {self.season}"

    @property
    def is_excluded(self) -> bool:
        return self.competition_season in EXCLUDED_COMPETITIONS


def _require_corpus() -> Path:
    root = paths.statsbomb
    if not root.is_dir() or not any(root.glob("events/*.json")):
        raise DatasetNotDownloadedError(
            f"StatsBomb corpus not found under {root}. "
            "Run: uv run python scripts/download_data.py statsbomb"
        )
    return root


def load_match_inventory(*, include_excluded: bool = False) -> list[MatchRef]:
    """Return every match in the downloaded corpus.

    The inventory is written by the acquisition step and is the authoritative list
    of what was downloaded - it is not re-derived from the filesystem.
    """
    root = _require_corpus()
    inventory_file = root / "match_inventory.json"
    if not inventory_file.is_file():
        raise DatasetNotDownloadedError(
            f"{inventory_file} is missing. Re-run the download to regenerate it."
        )
    records = json.loads(inventory_file.read_text())
    matches = [
        MatchRef(
            match_id=str(r["match_id"]),
            competition=r["competition"],
            season=r["season"],
            gender=r["gender"],
            date=r.get("date"),
            home=r.get("home"),
            away=r.get("away"),
        )
        for r in records
    ]
    if include_excluded:
        return matches
    return [m for m in matches if not m.is_excluded]


def events_path(match_id: str) -> Path:
    return paths.statsbomb / "events" / f"{match_id}.json"


def frames_path(match_id: str) -> Path:
    return paths.statsbomb / "three-sixty" / f"{match_id}.json"


def load_events(match_id: str) -> list[dict[str, Any]]:
    """All events for one match, in order."""
    path = events_path(match_id)
    if not path.is_file():
        raise DatasetNotDownloadedError(f"no event file for match {match_id} at {path}")
    return json.loads(path.read_text())


def load_frames(match_id: str) -> list[dict[str, Any]]:
    """All 360 freeze frames for one match.

    Raises :class:`CorruptFrameFileError` when the JSON cannot be parsed. Callers should
    skip the match and record it rather than attempting a repair.
    """
    path = frames_path(match_id)
    if not path.is_file():
        raise DatasetNotDownloadedError(f"no 360 file for match {match_id} at {path}")
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise CorruptFrameFileError(f"match {match_id}: unparseable 360 file ({exc})") from exc


def load_frame_index(match_id: str) -> dict[str, dict[str, Any]]:
    """Freeze frames keyed by ``event_uuid``, for joining onto events."""
    return {f["event_uuid"]: f for f in load_frames(match_id)}


def iter_matches(
    matches: list[MatchRef] | None = None,
    *,
    with_frames: bool = True,
    skip_corrupt: bool = True,
) -> Iterator[tuple[MatchRef, list[dict[str, Any]], dict[str, dict[str, Any]]]]:
    """Stream ``(match, events, frame_index)`` one match at a time.

    This is the main entry point for any full-corpus pass. Memory stays flat
    because nothing is accumulated across iterations.

    Args:
        matches: Subset to iterate. Defaults to the full inventory.
        with_frames: When False, the frame index is always empty and 360 files are
            not read - much faster for event-only work.
        skip_corrupt: Skip matches whose 360 file cannot be parsed. Set False to
            let :class:`CorruptFrameFileError` propagate.
    """
    for match in matches if matches is not None else load_match_inventory():
        events = load_events(match.match_id)
        frames: dict[str, dict[str, Any]] = {}
        if with_frames:
            try:
                frames = load_frame_index(match.match_id)
            except CorruptFrameFileError:
                if skip_corrupt:
                    continue
                raise
        yield match, events, frames


def iter_on_ball_actions(
    events: list[dict[str, Any]],
    frames: dict[str, dict[str, Any]] | None = None,
) -> Iterator[tuple[dict[str, Any], dict[str, Any] | None]]:
    """Yield ``(event, frame_or_None)`` for on-ball actions only.

    A frame of ``None`` means the action has no 360 context - roughly 13.6% of
    on-ball actions. That is data, not an error: carry it as a covariate rather
    than silently dropping the action.
    """
    frames = frames or {}
    for event in events:
        if event["type"]["name"] in ON_BALL_TYPES:
            yield event, frames.get(event["id"])


def count_visible_opponents(frame: dict[str, Any]) -> int:
    """Opponents visible in a freeze frame, out of 11."""
    return sum(1 for p in frame["freeze_frame"] if not p["teammate"])


def count_visible_players(frame: dict[str, Any]) -> int:
    """Total players visible in a freeze frame, out of 22."""
    return len(frame["freeze_frame"])
