"""Discovery and caching for the built tracking store.

Mirrors :mod:`beyond_the_result.gui.loading`: report what exists, say what
command produces what is missing, and never invent a stand-in.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd
import streamlit as st

from ..config import paths
from ..tracking import sportec
from ..tracking.build import tracking_dir
from .pitch3d import payload

BUILD_COMMAND = "uv run python scripts/build_tracking.py --match {match_id}"


@dataclass(frozen=True)
class TrackingMatch:
    """One match in the tracking store, built or not."""

    match_id: str
    title: str
    competition: str
    season: str
    built: bool
    frames_path: Path
    meta_path: Path
    events_path: Path
    source_complete: bool

    @property
    def label(self) -> str:
        state = "" if self.built else "  (not built)"
        return f"{self.title}{state}"

    def missing_message(self) -> str:
        if not self.source_complete:
            return (
                f"The DFL source files for {self.match_id} are incomplete. "
                "Run `uv run python scripts/download_data.py --dataset dfl`."
            )
        return (
            f"{self.title} has not been built yet. Run:\n\n"
            f"`{BUILD_COMMAND.format(match_id=self.match_id)}`"
        )


@st.cache_data(show_spinner=False)
def available_matches() -> list[TrackingMatch]:
    """Every DFL match on disk, with whether its tracking store is built."""
    out: list[TrackingMatch] = []
    for match_id, files in sportec.discover_matches(paths.dfl_idsse).items():
        directory = tracking_dir(match_id)
        frames = directory / "frames.parquet"
        # `meta.json` is written last, so it -- not `frames.parquet` -- is what
        # marks a build as finished. Checking the Parquet alone would call an
        # interrupted build ready and then fail reading the metadata.
        built = frames.exists() and (directory / "meta.json").exists()
        title, competition, season = match_id, "", ""
        if files.metadata is not None:
            meta = sportec.read_match_meta(files.metadata)
            title, competition, season = meta.title, meta.competition, meta.season
        out.append(
            TrackingMatch(
                match_id=match_id,
                title=title,
                competition=competition,
                season=season,
                built=built,
                frames_path=frames,
                meta_path=directory / "meta.json",
                events_path=directory / "events.parquet",
                source_complete=files.complete,
            )
        )
    return out


@st.cache_data(show_spinner=False)
def match_meta(meta_path: str) -> dict[str, Any]:
    return payload.load_meta(Path(meta_path).parent)


@st.cache_data(show_spinner=False)
def match_events(events_path: str) -> pd.DataFrame:
    """On-ball events for a built match, newest alignment info included."""
    return pd.read_parquet(events_path)


__all__ = [
    "BUILD_COMMAND",
    "TrackingMatch",
    "available_matches",
    "match_events",
    "match_meta",
]
