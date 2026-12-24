"""Streamlit wrapper around the 3D match viewer.

The frontend is served as static files -- no npm, no build step -- so this is a
thin ``declare_component`` wrapper plus the code that assembles its arguments.
Everything data-shaped lives in :mod:`payload`, which has no Streamlit import
and is tested without a browser.

The component returns a dict when the user interacts with it:

``{"type": "select", "objectId": ...}``
    a player was clicked, or the turf was clicked to clear the selection
``{"type": "needSegment", "period": ..., "firstFrame": ...}``
    playback reached the end of the loaded segment
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import streamlit as st
import streamlit.components.v1 as components

from . import payload

_FRONTEND = Path(__file__).resolve().parent / "frontend"

_component = components.declare_component("btr_pitch3d", path=str(_FRONTEND))


def frontend_files() -> list[Path]:
    """Every file served to the browser. Used by the tests."""
    return sorted(p for p in _FRONTEND.rglob("*") if p.is_file())


def build_meta(
    match_meta: dict[str, Any],
    *,
    period_bounds: dict[str, dict[str, int]],
    kit_overrides: dict[str, str] | None = None,
) -> dict[str, Any]:
    """Assemble the match-level argument: pitch, kits, identities, clock bounds.

    ``kit_overrides`` maps a team id to a replacement shirt colour. It exists
    because real fixtures occasionally pair two kits that are hard to tell apart
    on screen; when that happens the interface says so and offers the override
    rather than quietly repainting what the provider recorded.
    """
    teams = payload.describe_teams(match_meta)
    overrides = kit_overrides or {}
    for team in teams:
        if team["teamId"] in overrides:
            team["shirt"] = overrides[team["teamId"]]
            team["socks"] = overrides[team["teamId"]]
            team["overridden"] = True

    contrast = payload.kit_contrast(teams[0]["shirt"], teams[1]["shirt"])
    warning = None
    if contrast < payload.MIN_KIT_CONTRAST:
        warning = (
            f"The two recorded kits have a contrast ratio of {contrast:.2f}, "
            "which is hard to read on screen. Override a shirt colour in the sidebar."
        )

    match = match_meta["match"]
    # `BallPossession` is 1 or 2, indexing the teams in the order the
    # positions file lists them, which is the order of `meta["teams"]`.
    possession_teams = [team["teamId"] for team in teams]

    return {
        "matchId": match["match_id"],
        "title": match["title"],
        "pitch": match["pitch"],
        "frameRateHz": match["frame_rate_hz"],
        "directions": match["directions"],
        "kits": {team["teamId"]: team for team in teams},
        "possessionTeams": possession_teams,
        "players": payload.describe_players(match_meta),
        "periodStart": {p: b["first_frame"] for p, b in period_bounds.items()},
        "periodEnd": {p: b["last_frame"] for p, b in period_bounds.items()},
        "kitWarning": warning,
        "kitContrast": contrast,
    }


def match_viewer(
    *,
    meta: dict[str, Any] | None = None,
    segment: dict[str, Any] | None = None,
    overlays: dict[str, Any] | None = None,
    selected: str | None = None,
    seek_frame: int | None = None,
    continue_playback: bool = False,
    player_scale: float = 1.0,
    height: int = 680,
    error: str | None = None,
    key: str = "pitch3d",
) -> dict[str, Any] | None:
    """Render the viewer. Returns the frontend's last interaction, if any."""
    return _component(
        meta=meta,
        segment=segment,
        overlays=overlays,
        selected=selected,
        seekFrame=seek_frame,
        continuePlayback=continue_playback,
        playerScale=player_scale,
        height=height,
        error=error,
        key=key,
        default=None,
    )


@st.cache_data(show_spinner=False)
def cached_segment(
    frames_path: str,
    period: int,
    first_frame: int,
    n_frames: int,
    stride: int,
) -> dict[str, Any]:
    """Cache decoded segments so scrubbing back and forth does not re-read Parquet.

    Keyed on the path string rather than a ``Path`` so Streamlit can hash it.
    """
    return payload.read_segment(
        Path(frames_path),
        period=period,
        first_frame=first_frame,
        n_frames=n_frames,
        stride=stride,
    ).to_dict()


__all__ = ["build_meta", "cached_segment", "frontend_files", "match_viewer"]
