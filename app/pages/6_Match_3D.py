"""Replay a real match in 3D, driven entirely by the DFL tracking data."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from beyond_the_result.gui import tracking_loading as tracking
from beyond_the_result.gui.pitch3d import component as viewer3d
from beyond_the_result.gui.pitch3d import context as moment_context
from beyond_the_result.gui.pitch3d import payload as pitch_payload

st.set_page_config(page_title="3D match · Beyond the Result", page_icon="⚽", layout="wide")

# The viewer should own the window, so the page chrome is kept to a caption and
# the usual Streamlit top padding is trimmed.
st.markdown(
    "<style>div.block-container{padding-top:2.2rem;padding-bottom:0.4rem;max-width:none}</style>",
    unsafe_allow_html=True,
)

matches = tracking.available_matches()
if not matches:
    st.title("3D match replay")
    st.info(
        "No DFL/IDSSE tracking data found in `data/external/dfl-idsse`. Run "
        "`uv run python scripts/download_data.py --dataset dfl`."
    )
    st.stop()

# --------------------------------------------------------------------------- #
# Sidebar: what to show
# --------------------------------------------------------------------------- #
st.sidebar.header("Match")
selected = st.sidebar.selectbox(
    "Fixture",
    options=matches,
    format_func=lambda m: m.label,
    index=next((i for i, m in enumerate(matches) if m.built), 0),
)

if not selected.built:
    st.title("3D match replay")
    st.warning(selected.missing_message())
    st.caption(
        "Building one match takes about 20 seconds and writes roughly 39 MB to "
        "`data/processed/tracking/`. The source XML is never modified."
    )
    st.stop()

meta = tracking.match_meta(str(selected.meta_path))
events = tracking.match_events(str(selected.events_path))
period_bounds = meta["build"]["periods"]

st.sidebar.caption(
    f"{selected.competition} {selected.season} · matchday {meta['match']['match_day']}\n\n"
    f"{meta['match']['stadium']} · result {meta['match']['result']}"
)

period = st.sidebar.radio(
    "Half", options=[int(p) for p in sorted(period_bounds)], format_func=lambda p: f"Half {p}"
)
bounds = period_bounds[str(period)]
first_frame, last_frame = bounds["first_frame"], bounds["last_frame"]
frame_rate = meta["match"]["frame_rate_hz"]

st.sidebar.header("View")
segment_seconds = st.sidebar.select_slider(
    "Segment length",
    options=[30, 60, 120, 240],
    value=pitch_payload.DEFAULT_SEGMENT_SECONDS,
    help=(
        "How much play is loaded at once. Playback runs in the browser within a "
        "segment; only crossing its edge costs a reload."
    ),
)
stride = st.sidebar.select_slider(
    "Transport sample rate",
    options=[1, 2, 4],
    value=2,
    format_func=lambda s: f"{frame_rate / s:.1f} Hz",
    help=(
        "Subsamples the 25 Hz store for transport only. The viewer interpolates "
        "between samples; the stored data is untouched and no analysis reads this."
    ),
)
player_scale = st.sidebar.slider(
    "Player model scale",
    min_value=1.0,
    max_value=2.0,
    value=1.0,
    step=0.1,
    help=(
        "1.0 is true human scale against a real 105x68 m pitch. Raising it makes "
        "players easier to see from a wide camera. Positions never move; only the "
        "models' size changes."
    ),
)

# --------------------------------------------------------------------------- #
# Where in the match
# --------------------------------------------------------------------------- #
if "pitch3d_frame" not in st.session_state:
    st.session_state.pitch3d_frame = {}
state_key = f"{selected.match_id}:{period}"
start_frame = st.session_state.pitch3d_frame.get(state_key, first_frame)
start_frame = max(first_frame, min(start_frame, last_frame))

n_frames = int(segment_seconds * frame_rate)


def _clock(frame: int) -> str:
    seconds = (frame - first_frame) / frame_rate + (45 * 60 if period == 2 else 0)
    return f"{int(seconds // 60):02d}:{int(seconds % 60):02d}"


jump = st.sidebar.slider(
    "Jump to",
    min_value=first_frame,
    max_value=last_frame,
    value=int(start_frame),
    step=int(frame_rate),
    format="frame %d",
    help=f"Half {period} runs from frame {first_frame:,} to {last_frame:,}.",
)
st.sidebar.caption(f"Segment starts at {_clock(jump)} (clock from the first tracked frame).")
if jump != start_frame:
    st.session_state.pitch3d_frame[state_key] = jump
    start_frame = jump

# --------------------------------------------------------------------------- #
# Kit contrast override
# --------------------------------------------------------------------------- #
teams = pitch_payload.describe_teams(meta)
contrast = pitch_payload.kit_contrast(teams[0]["shirt"], teams[1]["shirt"])
overrides: dict[str, str] = {}
if contrast < pitch_payload.MIN_KIT_CONTRAST:
    st.sidebar.header("Kit colours")
    st.sidebar.warning(
        f"The recorded kits have a contrast ratio of {contrast:.2f}. "
        "They will be hard to tell apart on screen."
    )
    for team in teams:
        new = st.sidebar.color_picker(
            f"{team['name']} shirt", value=team["shirt"], key=f"kit_{team['teamId']}"
        )
        if new.lower() != team["shirt"].lower():
            overrides[team["teamId"]] = new

# --------------------------------------------------------------------------- #
# The viewer
# --------------------------------------------------------------------------- #
segment = viewer3d.cached_segment(
    str(selected.frames_path), period, int(start_frame), n_frames, int(stride)
)
view_meta = viewer3d.build_meta(meta, period_bounds=period_bounds, kit_overrides=overrides)
names = {pid: f"{p['shirtNumber']} {p['name']}" for pid, p in view_meta["players"].items()}
team_names = {t["teamId"]: t["name"] for t in teams}

# --------------------------------------------------------------------------- #
# Which decision to draw
# --------------------------------------------------------------------------- #
st.sidebar.header("Decision")
passes = moment_context.pass_events(events, period, int(start_frame), int(start_frame) + n_frames)

moment = None
if passes.empty:
    st.sidebar.caption("No recorded passes fall inside this segment.")
    show_decision = False
else:
    show_decision = st.sidebar.checkbox("Show the decision on the pitch", value=True)
    choices = list(passes.itertuples())
    chosen = st.sidebar.selectbox(
        "On-ball action",
        options=choices,
        format_func=lambda r: (
            f"{_clock(int(r.frame))}  {names.get(r.player_id, '?')}"
            f" → {names.get(r.recipient_id, '?')}"
        ),
    )
    if show_decision:
        frames_at = pd.read_parquet(
            selected.frames_path,
            filters=[("period", "=", period), ("frame", "=", int(chosen.frame))],
        )
        moment = moment_context.describe_moment(
            frames_at,
            period=period,
            frame=int(chosen.frame),
            carrier_id=chosen.player_id,
            carrier_team=chosen.team_id,
            recipient_id=chosen.recipient_id,
            evaluation=chosen.evaluation,
            kind=chosen.kind,
        )

st.markdown(f"#### {meta['match']['title']}")

result = viewer3d.match_viewer(
    meta=view_meta,
    segment=segment,
    overlays=moment.to_overlays() if moment else None,
    seek_frame=int(moment.frame) if moment else None,
    player_scale=player_scale,
    height=720,
    key=f"viewer-{selected.match_id}",
)

# Playback that runs off the end of a segment asks for the next one.
if isinstance(result, dict) and result.get("type") == "needSegment":
    requested = int(result["firstFrame"])
    if first_frame <= requested <= last_frame and requested != start_frame:
        st.session_state.pitch3d_frame[state_key] = requested
        st.rerun()

# --------------------------------------------------------------------------- #
# Below the pitch: what is in this segment
# --------------------------------------------------------------------------- #
window = events[
    (events.period == period)
    & (events.frame >= start_frame)
    & (events.frame <= start_frame + n_frames)
].copy()

left, right = st.columns([3, 2])

with left:
    st.markdown("##### On-ball events in this segment")
    if window.empty:
        st.caption("No recorded events fall inside this window.")
    else:
        table = window.assign(
            clock=window.frame.map(_clock),
            player=window.player_id.map(names).fillna("—"),
            recipient=window.recipient_id.map(names).fillna("—"),
            team=window.team_id.map(team_names).fillna("—"),
        )[["clock", "frame", "kind", "team", "player", "recipient", "evaluation", "alignment"]]
        st.dataframe(table, hide_index=True, width="stretch", height=240)

with right:
    if moment is not None:
        st.markdown("##### The decision on the pitch")
        carrier = names.get(moment.carrier_id, moment.carrier_id)
        recipient = names.get(moment.recipient_id, moment.recipient_id)
        verdict = {
            "successfullyCompleted": "completed",
            "unsuccessful": "did not reach its target",
        }.get(moment.evaluation or "", moment.evaluation or "not recorded")
        nearest = (
            f"{moment.nearest_opponent_m:.1f} m"
            if moment.nearest_opponent_m is not None
            else "no opponent tracked"
        )
        st.markdown(
            f"**{carrier}** played a `{moment.kind}` to **{recipient}**, which *{verdict}*. "
            f"Nearest opponent to the passer at that moment: **{nearest}**."
        )
        table = moment_context.context_table(moment, names)
        if not table.empty:
            st.dataframe(table, hide_index=True, width="stretch", height=190)
            st.caption(
                "Teammates on the pitch at the moment of the pass, with the distance to "
                "each and how many opponents stood in the corridor towards them "
                f"(half-width {moment_context.LANE_HALF_WIDTH_M:.1f} m, the same definition "
                "the model's `opponents_in_lane` feature uses). This is **geometry over "
                "observed positions, not a scored candidate menu** — no option here "
                "carries a value, and the ordering is by lane congestion, not by quality."
            )
        st.warning(
            "**No recommended option is shown, because none exists for this data.** "
            "The decision-quality model is fitted and validated on StatsBomb 360 "
            "freeze frames; scoring these DFL tracking frames instead is the "
            "open cross-domain question, not a free extension. Real `DQ` output "
            "is on the Decision explorer page.",
            icon="⚠️",
        )
        st.divider()

    st.markdown("##### What drives this view")
    st.markdown(
        f"""
- **Source** DFL/Sportec IDSSE, {selected.competition} {selected.season}, CC-BY 4.0.
- **Positions** {meta['build']['n_rows']:,} rows at {frame_rate:.0f} Hz for
  {meta['build']['n_objects']} tracked objects, read from the provider unchanged.
- **Identities** shirt numbers, names, positions and kit colours all come from the
  match metadata. None is invented.
- **Ball** rendered from the recorded `X`, `Y` and `Z`, so its height is real.
- **Derived for display only** `{', '.join(meta['build']['derived_columns'])}` —
  player facing, computed from the position series because the provider's own
  direction field is not a heading.
"""
    )
    st.info(
        "**Decision-quality overlays are not shown here.** The trained models in "
        "this project are fitted on StatsBomb 360 freeze frames, and their scored "
        "outputs exist for those decisions — not for these DFL frames. Showing a "
        "`DQ` value over this replay would mean scoring a different data source "
        "than the one the model was validated on. See the Decision explorer page "
        "for real model output.",
        icon="ℹ️",
    )
