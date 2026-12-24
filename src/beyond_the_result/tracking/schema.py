"""Coordinate contract and record types for tracking data.

Every tracking source in this project is converted to ONE canonical frame
before anything downstream touches it. Mixing conventions is the single most
likely way to silently produce a wrong picture, so the conversion lives here
and nowhere else.

Canonical pitch frame ("BTR metres")
------------------------------------
* Units: metres.
* Origin: the centre spot.
* ``+x``: towards the goal on the **right** of the default camera view.
* ``+y``: towards the **far** touchline from the default camera view.
* Extent: ``x in [-length/2, +length/2]``, ``y in [-width/2, +width/2]``.
* Out-of-bounds values are legal and expected: players and the ball leave the
  pitch. Nothing clamps them.

Source conventions, measured from the files in ``data/external`` and
``data/raw`` (see ``tests/test_tracking.py``, which asserts each one):

===========================  ==============  ====================  ==============
source                       origin          x range               y range
===========================  ==============  ====================  ==============
DFL/Sportec positions XML    centre spot     [-52.5, 52.5] metres  [-34, 34] m
DFL/Sportec events XML       corner          [0, 105] metres       [0, 68] m
StatsBomb events / 360       corner, y down  [0, 120] "yards"      [0, 80]
===========================  ==============  ====================  ==============

So DFL tracking is already canonical; DFL events need re-centring; StatsBomb
needs re-centring, rescaling AND a y flip. ``PitchFrame`` performs each of
these and is the only place that may.

Three.js
--------
The renderer is right-handed with ``+y`` up, so the pitch lies in the x/z
plane. The conversion is ``(three.x, three.y, three.z) = (btr.x, height, -btr.y)``
and is applied once, in the frontend, in ``pitchToWorld``. Keeping it out of
Python means every Python-side number in this project stays in one system.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Final

#: Ball identifier in the canonical frame table. DFL uses ``TeamId="BALL"``;
#: other providers use other sentinels, so the table uses this one throughout.
BALL_OBJECT_ID: Final = "BALL"

#: Tracking sample rate of the DFL/IDSSE positions files, in hertz. Measured
#: from the ``T`` attribute: consecutive frames are 0.040 s apart.
DFL_FRAME_RATE_HZ: Final = 25.0

#: StatsBomb's nominal pitch, in its own units. StatsBomb calls these yards but
#: they are not yards; they are a fixed 120x80 grid that every match is mapped
#: onto regardless of the real pitch. Converting to metres therefore assumes a
#: pitch size, which is why cross-source comparison needs care.
STATSBOMB_LENGTH: Final = 120.0
STATSBOMB_WIDTH: Final = 80.0


@dataclass(frozen=True)
class PitchFrame:
    """A pitch of known size, and the conversions into the canonical frame.

    ``length`` and ``width`` are the real pitch dimensions in metres, as
    reported by the provider (DFL gives ``PitchX``/``PitchY`` per match).
    """

    length: float = 105.0
    width: float = 68.0

    @property
    def half_length(self) -> float:
        return self.length / 2.0

    @property
    def half_width(self) -> float:
        return self.width / 2.0

    # -- conversions into the canonical frame ------------------------------- #
    def from_dfl_tracking(self, x: float, y: float) -> tuple[float, float]:
        """DFL positions XML is already canonical. Identity, kept explicit."""
        return (x, y)

    def from_dfl_event(self, x: float, y: float) -> tuple[float, float]:
        """DFL events XML measures from a corner, in metres on the same pitch."""
        return (x - self.half_length, y - self.half_width)

    def from_statsbomb(self, x: float, y: float) -> tuple[float, float]:
        """StatsBomb: corner origin, y increasing *downwards*, 120x80 grid.

        Rescaled onto this pitch. The y flip is the part that is easy to get
        wrong and invisible once rendered, so it is asserted in the tests.
        """
        return (
            x / STATSBOMB_LENGTH * self.length - self.half_length,
            self.half_width - y / STATSBOMB_WIDTH * self.width,
        )


#: The pitch every DFL/IDSSE match in this dataset is played on. All seven
#: matchinformation files report PitchX=105.00, PitchY=68.00.
DFL_PITCH: Final = PitchFrame(105.0, 68.0)


@dataclass(frozen=True)
class Player:
    """A tracked player's identity, as recorded by the provider.

    Nothing here is invented. ``shirt_number`` comes from the provider's
    metadata; if a provider does not supply one, the field is ``None`` and the
    interface says so rather than making one up.
    """

    person_id: str
    team_id: str
    shirt_number: int | None
    first_name: str
    last_name: str
    short_name: str
    playing_position: str | None
    starting: bool

    @property
    def display_name(self) -> str:
        return self.short_name or f"{self.first_name} {self.last_name}".strip()


@dataclass(frozen=True)
class Team:
    """A team, with the kit colours the provider recorded for this match."""

    team_id: str
    name: str
    role: str  # "home" | "guest"
    shirt_colour: str
    shorts_colour: str
    number_colour: str
    formation: str | None
    players: tuple[Player, ...] = field(default_factory=tuple)

    @property
    def is_home(self) -> bool:
        return self.role == "home"


@dataclass(frozen=True)
class MatchMeta:
    """Everything needed to render a match that is not per-frame."""

    match_id: str
    competition: str
    season: str
    match_day: str | None
    title: str
    result: str | None
    stadium: str | None
    kickoff: str | None
    pitch: PitchFrame
    frame_rate_hz: float
    teams: tuple[Team, ...]
    #: ``{game_section: {"left": team_id, "right": team_id}}`` from the KickOff
    #: event. Teams change ends at half time; without this the replay would
    #: show the second half attacking the wrong way.
    directions: dict[str, dict[str, str]] = field(default_factory=dict)

    def team(self, team_id: str) -> Team | None:
        return next((t for t in self.teams if t.team_id == team_id), None)

    def player(self, person_id: str) -> Player | None:
        for t in self.teams:
            for p in t.players:
                if p.person_id == person_id:
                    return p
        return None


__all__ = [
    "BALL_OBJECT_ID",
    "DFL_FRAME_RATE_HZ",
    "DFL_PITCH",
    "STATSBOMB_LENGTH",
    "STATSBOMB_WIDTH",
    "MatchMeta",
    "PitchFrame",
    "Player",
    "Team",
]
