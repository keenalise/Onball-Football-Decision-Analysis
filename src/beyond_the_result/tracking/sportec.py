"""Readers for the DFL/Sportec IDSSE open dataset.

Seven complete Bundesliga / 2. Bundesliga matches from 2022/23, released by the
DFL under CC-BY 4.0 (Bassek et al., *Scientific Data* 12:195, 2025;
doi:10.1038/s41597-025-04505-y). Each match ships three XML files:

``DFL_02_01_matchinformation_*.xml``
    Teams, squads with shirt numbers, kit colours, pitch size. ~12 kB.
``DFL_04_03_positions_raw_observed_*.xml``
    25 Hz positions for every player and the ball. 330-400 MB.
``DFL_03_02_events_raw_*.xml``
    Match events with the acting player and, for passes, the recipient. ~700 kB.

Why a reader here rather than ``kloppy.sportec``
-----------------------------------------------
kloppy is a project dependency and does read this format. It is used in the
tests as an independent check on this module. It is not used at runtime because
it materialises a whole match as one DataFrame of Python objects, and the
viewer needs a streaming pass that writes a compact columnar file once. The
cost of that choice is that this module must be verified against kloppy, which
``tests/test_tracking.py::test_matches_kloppy`` does.

Field semantics, measured rather than assumed
---------------------------------------------
The ``Frame`` elements carry ``X``, ``Y``, (``Z`` for the ball), ``D``, ``S``,
``A`` and ``M``. Of these:

* ``S`` is speed in **km/h**. Measured: the median ratio of ``S`` to a central
  finite difference of position over a full half is 3.611, i.e. 3.6 (km/h per
  m/s) to within noise.
* ``D`` is **not** a heading. Over a full half, 55% of its values exceed 2*pi
  (max 186.33), so it cannot be an angle in radians, and it does not track a
  finite-difference heading in degrees either. Its meaning is not documented in
  the files, so this module does not read it and nothing in the project uses
  it. Player facing is derived from the position series instead
  (:func:`beyond_the_result.tracking.build.derive_heading`).
* ``M`` takes values 1, 2, 3 on players and 97-98 on the ball; also
  undocumented, also unused.
"""

from __future__ import annotations

import re
import xml.etree.ElementTree as ET
from collections.abc import Iterator
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path

import numpy as np

from .schema import BALL_OBJECT_ID, DFL_FRAME_RATE_HZ, MatchMeta, PitchFrame, Player, Team

#: ``DFL_02_01_matchinformation_DFL-COM-000002_DFL-MAT-J03WPY.xml`` -> ``J03WPY``
_MATCH_ID_RE = re.compile(r"DFL-MAT-([A-Z0-9]+)\.xml$")

_KIND_PREFIXES = {
    "metadata": "DFL_02_01_matchinformation_",
    "events": "DFL_03_02_events_raw_",
    "positions": "DFL_04_03_positions_raw_observed_",
}


@dataclass(frozen=True)
class MatchFiles:
    """The three files that make up one match. Any may be absent."""

    match_id: str
    metadata: Path | None = None
    positions: Path | None = None
    events: Path | None = None

    @property
    def complete(self) -> bool:
        return all(p is not None and p.exists() for p in (self.metadata, self.positions, self.events))

    def resolved(self) -> tuple[Path, Path, Path]:
        """``(metadata, positions, events)``, raising if any is absent.

        Callers need non-optional paths; a bare ``complete`` check does not
        narrow the types, and silently proceeding with ``None`` would fail
        deeper in with a worse message.
        """
        missing = [
            name
            for name in ("metadata", "positions", "events")
            if getattr(self, name) is None or not getattr(self, name).exists()
        ]
        if missing:
            raise FileNotFoundError(f"{self.match_id}: missing {', '.join(missing)}")
        assert self.metadata and self.positions and self.events  # narrowed by the check above
        return self.metadata, self.positions, self.events


def discover_matches(directory: Path) -> dict[str, MatchFiles]:
    """Group the XML files in ``directory`` by match id.

    Returns ``{short_match_id: MatchFiles}``, e.g. ``{"J03WPY": ...}``. Missing
    files leave the corresponding field ``None`` rather than raising, so the
    interface can report what is available instead of failing to start.
    """
    found: dict[str, dict[str, Path]] = {}
    for path in sorted(directory.glob("DFL_*.xml")):
        m = _MATCH_ID_RE.search(path.name)
        if m is None:
            continue
        kind = next((k for k, pre in _KIND_PREFIXES.items() if path.name.startswith(pre)), None)
        if kind is None:
            continue
        found.setdefault(m.group(1), {})[kind] = path
    return {mid: MatchFiles(match_id=mid, **kinds) for mid, kinds in sorted(found.items())}


# --------------------------------------------------------------------------- #
# Metadata
# --------------------------------------------------------------------------- #
def _children(parent: ET.Element, tag: str) -> list[ET.Element]:
    """Children of ``parent/tag``, or an empty list when the tag is absent."""
    found = parent.find(tag)
    return [] if found is None else list(found)


def _int_or_none(value: str | None) -> int | None:
    try:
        return int(value) if value not in (None, "") else None
    except ValueError:
        return None


def read_match_meta(metadata_path: Path, events_path: Path | None = None) -> MatchMeta:
    """Parse ``matchinformation`` into a :class:`MatchMeta`.

    ``events_path``, when given, is read only for the ``KickOff`` elements,
    which name which team attacks which end in each half.
    """
    root = ET.parse(metadata_path).getroot()
    info = root.find("MatchInformation")
    if info is None:
        raise ValueError(f"{metadata_path.name}: no <MatchInformation> element")
    general = info.find("General")
    environment = info.find("Environment")
    if general is None or environment is None:
        raise ValueError(f"{metadata_path.name}: missing <General> or <Environment>")

    pitch = PitchFrame(
        length=float(environment.get("PitchX", "105.0")),
        width=float(environment.get("PitchY", "68.0")),
    )

    teams: list[Team] = []
    # `find(...) or []` is wrong on an Element: an element with no children is
    # falsy, and testing it is deprecated and will raise in a future Python.
    teams_el = info.find("Teams")
    for team_el in [] if teams_el is None else list(teams_el):
        players = tuple(
            Player(
                person_id=p.get("PersonId", ""),
                team_id=team_el.get("TeamId", ""),
                shirt_number=_int_or_none(p.get("ShirtNumber")),
                first_name=p.get("FirstName", ""),
                last_name=p.get("LastName", ""),
                short_name=p.get("Shortname", ""),
                playing_position=p.get("PlayingPosition"),
                starting=p.get("Starting") == "true",
            )
            for p in _children(team_el, "Players")
        )
        teams.append(
            Team(
                team_id=team_el.get("TeamId", ""),
                name=team_el.get("TeamName", ""),
                role=team_el.get("Role", ""),
                shirt_colour=team_el.get("PlayerShirtMainColor", ""),
                shorts_colour=team_el.get("PlayerShirtSecondaryColor", ""),
                number_colour=team_el.get("PlayerShirtNumberColor", ""),
                formation=team_el.get("LineUp"),
                players=players,
            )
        )

    directions = read_playing_directions(events_path) if events_path else {}

    return MatchMeta(
        match_id=general.get("MatchId", metadata_path.stem),
        competition=general.get("CompetitionName", ""),
        season=general.get("Season", ""),
        match_day=general.get("MatchDay"),
        title=general.get("MatchTitle", ""),
        result=general.get("Result"),
        stadium=environment.get("StadiumName"),
        kickoff=general.get("KickoffTime"),
        pitch=pitch,
        frame_rate_hz=DFL_FRAME_RATE_HZ,
        teams=tuple(teams),
        directions=directions,
    )


def read_playing_directions(events_path: Path) -> dict[str, dict[str, str]]:
    """Which team attacks which end, per half, from the ``KickOff`` elements.

    Returns ``{"firstHalf": {"left": team_id, "right": team_id}, ...}``. Teams
    swap ends at half time, so a replay that ignores this draws the second half
    attacking the wrong way.
    """
    directions: dict[str, dict[str, str]] = {}
    for _event, child in _iter_event_children(events_path):
        if child.tag != "KickOff":
            continue
        section = child.get("GameSection")
        left, right = child.get("TeamLeft"), child.get("TeamRight")
        if section and left and right:
            directions.setdefault(section, {"left": left, "right": right})
    return directions


def _iter_event_children(events_path: Path) -> Iterator[tuple[ET.Element, ET.Element]]:
    """Yield ``(event_element, type_child)`` pairs.

    The DFL schema puts the event type in the name of a child element rather
    than an attribute, so ``<Event ...><Play .../></Event>`` is a pass. Events
    may nest further (``<KickOff><Play/></KickOff>``); this yields the direct
    children only, and callers look deeper when they need to.
    """
    for event in ET.parse(events_path).getroot():
        if event.tag != "Event":
            continue
        for child in event:
            yield event, child


# --------------------------------------------------------------------------- #
# Positions
# --------------------------------------------------------------------------- #
@dataclass
class ObjectTrack:
    """One object's positions within one half, as parallel arrays."""

    object_id: str
    team_id: str
    game_section: str
    frames: np.ndarray  # int32  — provider frame number ``N``
    x: np.ndarray  # float32 — canonical metres
    y: np.ndarray  # float32
    speed_kmh: np.ndarray  # float32
    z: np.ndarray | None = None  # float32, ball only
    ball_possession: np.ndarray | None = None  # int8, ball only
    ball_status: np.ndarray | None = None  # int8, ball only
    #: ISO timestamp of the first frame, used to align the events file.
    first_timestamp: str = ""

    def __len__(self) -> int:
        return int(self.frames.size)


def iter_object_tracks(positions_path: Path) -> Iterator[ObjectTrack]:
    """Stream the positions file one ``<FrameSet>`` at a time.

    The file is FrameSet-major: every frame for one player in one half, then
    the next player. At 330-400 MB per match this must not be held in memory as
    a tree, so it is read with ``iterparse`` and each element is cleared as soon
    as it has been consumed.

    The ball's FrameSet is identified by ``TeamId="BALL"`` and carries three
    extra attributes (``Z``, ``BallPossession``, ``BallStatus``) that player
    FrameSets do not.
    """
    header: dict[str, str] = {}
    rows: list[tuple[float, ...]] = []
    is_ball = False
    first_ts = ""

    context = ET.iterparse(positions_path, events=("start", "end"))
    for event, element in context:
        if event == "start" and element.tag == "FrameSet":
            header = dict(element.attrib)
            is_ball = header.get("TeamId") == BALL_OBJECT_ID
            rows = []
            first_ts = ""
        elif event == "end" and element.tag == "Frame":
            if header:
                if not first_ts:
                    first_ts = element.get("T", "")
                if is_ball:
                    rows.append(
                        (
                            float(element.get("N", 0)),
                            float(element.get("X", "nan")),
                            float(element.get("Y", "nan")),
                            float(element.get("S", "nan")),
                            float(element.get("Z", "nan")),
                            float(element.get("BallPossession", "0")),
                            float(element.get("BallStatus", "0")),
                        )
                    )
                else:
                    rows.append(
                        (
                            float(element.get("N", 0)),
                            float(element.get("X", "nan")),
                            float(element.get("Y", "nan")),
                            float(element.get("S", "nan")),
                        )
                    )
            element.clear()
        elif event == "end" and element.tag == "FrameSet":
            if header and rows:
                block = np.asarray(rows, dtype=np.float64)
                yield ObjectTrack(
                    object_id=BALL_OBJECT_ID if is_ball else header.get("PersonId", ""),
                    team_id=header.get("TeamId", ""),
                    game_section=header.get("GameSection", ""),
                    frames=block[:, 0].astype(np.int32),
                    x=block[:, 1].astype(np.float32),
                    y=block[:, 2].astype(np.float32),
                    speed_kmh=block[:, 3].astype(np.float32),
                    z=block[:, 4].astype(np.float32) if is_ball else None,
                    ball_possession=block[:, 5].astype(np.int8) if is_ball else None,
                    ball_status=block[:, 6].astype(np.int8) if is_ball else None,
                    first_timestamp=first_ts,
                )
            header, rows, is_ball = {}, [], False
            element.clear()


def read_pitch_size(positions_path: Path) -> PitchFrame:
    """Read only the ``<PitchSize>`` element, stopping before the frames."""
    for _event, element in ET.iterparse(positions_path, events=("end",)):
        if element.tag == "PitchSize":
            return PitchFrame(float(element.get("X", "105")), float(element.get("Y", "68")))
        if element.tag == "FrameSet":  # went past it
            break
    return PitchFrame()


# --------------------------------------------------------------------------- #
# Events
# --------------------------------------------------------------------------- #
#: Event children that carry an acting ``Player`` and a pitch position, i.e.
#: the on-ball actions this project cares about. Others (cautions, whistles,
#: substitutions) are read but carry no position.
#: ``GameSection`` -> period number, matching the positions file.
PERIOD_BY_SECTION = {"firstHalf": 1, "secondHalf": 2}

ON_BALL_EVENTS = frozenset(
    {"Play", "ShotAtGoal", "OtherBallAction", "ThrowIn", "GoalKick", "CornerKick", "FreeKick"}
)


def _parse_dfl_time(raw: str) -> datetime | None:
    """Parse a DFL timestamp. Offsets vary between files (+00:00 and +02:00),
    so these must be parsed as aware datetimes; dropping the offset would shift
    the events file two hours away from the positions file."""
    try:
        return datetime.fromisoformat(raw)
    except (TypeError, ValueError):
        return None


@dataclass(frozen=True)
class MatchEvent:
    """One on-ball event, with positions in the canonical frame."""

    event_id: str
    kind: str
    timestamp: datetime | None
    #: Half, where the event names it. Only ``KickOff`` and ``FinalWhistle``
    #: carry ``GameSection``; everything else leaves this ``None`` and is
    #: placed by timestamp alone, which is unambiguous because the halves are
    #: an hour apart.
    period: int | None
    team_id: str | None
    player_id: str | None
    recipient_id: str | None
    x: float | None
    y: float | None
    source_x: float | None
    source_y: float | None
    evaluation: str | None
    attributes: dict[str, str]


def read_events(events_path: Path, pitch: PitchFrame) -> list[MatchEvent]:
    """Parse the events file, converting positions into the canonical frame.

    The events file measures from a corner in metres (``X-Position`` 52.50,
    ``Y-Position`` 34.00 for a kick-off on a 105x68 pitch), whereas the
    positions file measures from the centre spot. :meth:`PitchFrame.from_dfl_event`
    reconciles them.
    """
    out: list[MatchEvent] = []
    for event, child in _iter_event_children(events_path):
        # A KickOff wraps the pass that restarts play; the pass is what matters.
        node = child
        if child.tag in ("KickOff", "ThrowIn", "GoalKick", "CornerKick", "FreeKick"):
            inner = child.find("Play")
            if inner is not None:
                node = inner
        if node.tag not in ON_BALL_EVENTS:
            continue

        def _coord(attr: str, _el: ET.Element = event) -> float | None:
            # `_el` is bound at definition time on purpose: a late-bound
            # closure over the loop variable is how this project previously
            # produced a table of NaNs (see CONTEXT.md on the Franks loop).
            raw = _el.get(attr)
            return float(raw) if raw not in (None, "") else None

        x, y = _coord("X-Position"), _coord("Y-Position")
        sx, sy = _coord("X-Source-Position"), _coord("Y-Source-Position")
        cx, cy = (pitch.from_dfl_event(x, y) if x is not None and y is not None else (None, None))
        csx, csy = (
            pitch.from_dfl_event(sx, sy) if sx is not None and sy is not None else (None, None)
        )

        section = child.get("GameSection") or node.get("GameSection")
        out.append(
            MatchEvent(
                event_id=event.get("EventId", ""),
                kind=child.tag if node is child else f"{child.tag}/{node.tag}",
                timestamp=_parse_dfl_time(event.get("EventTime", "")),
                period=PERIOD_BY_SECTION.get(section or ""),
                team_id=node.get("Team"),
                player_id=node.get("Player"),
                recipient_id=node.get("Recipient"),
                x=cx,
                y=cy,
                source_x=csx,
                source_y=csy,
                evaluation=node.get("Evaluation"),
                attributes=dict(node.attrib),
            )
        )
    return out


__all__ = [
    "ON_BALL_EVENTS",
    "PERIOD_BY_SECTION",
    "MatchEvent",
    "MatchFiles",
    "ObjectTrack",
    "discover_matches",
    "iter_object_tracks",
    "read_events",
    "read_match_meta",
    "read_pitch_size",
    "read_playing_directions",
]
