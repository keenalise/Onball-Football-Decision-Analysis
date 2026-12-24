"""Tactical context for a single on-ball moment, computed from tracking.

What this module is allowed to produce, and what it is not
----------------------------------------------------------
Everything here is **geometry over observed positions**: who was on the pitch,
how far away the nearest opponent stood, how many opponents sat in the corridor
towards a teammate. All of it is recomputable from the provider's own
coordinates and none of it is a prediction.

It is deliberately *not* a candidate menu and *not* a decision-quality score.
The trained models in this project are fitted on StatsBomb 360 freeze frames
and their scored outputs exist for those decisions. Producing a ``DQ`` here
would mean running the model on a different data source than the one it was
validated on, which is the open cross-domain question (objective O7), not
something to quietly assume. So :func:`describe_moment` returns
``model_available=False`` and the interface says so.

The lane-width and pressure definitions are imported from
``features.geometry`` rather than restated, so the picture on the pitch uses
the same definition of "an opponent in the lane" as the model does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from ...features import geometry

#: Passing-corridor half-width in **metres**. ``features.geometry`` defaults to
#: 3.0 StatsBomb units, which its own docstring puts at about 2.6 m; tracking
#: is metric, so the metric equivalent is passed explicitly rather than letting
#: a unit mismatch silently widen the corridor by 15%.
LANE_HALF_WIDTH_M = 3.0 * geometry.UNITS_TO_METRES[1]


@dataclass
class Moment:
    """One on-ball moment, with everything the viewer needs to draw it."""

    frame: int
    period: int
    carrier_id: str | None
    carrier_team: str | None
    recipient_id: str | None
    evaluation: str | None
    kind: str
    teammates: list[str] = field(default_factory=list)
    opponents: list[str] = field(default_factory=list)
    nearest_opponent_m: float | None = None
    lane_opponents: dict[str, int] = field(default_factory=dict)
    distances_m: dict[str, float] = field(default_factory=dict)
    model_available: bool = False

    def to_overlays(self) -> dict[str, Any]:
        """The overlay payload for the frontend."""
        lines = []
        if self.carrier_id and self.recipient_id:
            lines.append(
                {
                    "source": "observed",
                    "fromId": self.carrier_id,
                    "toId": self.recipient_id,
                    "label": "pass played",
                }
            )
        legend = [{"colour": "#9aa4b2", "label": "teammate on the pitch (geometry)"}]
        if lines:
            legend.insert(0, {"colour": "#2a78d6", "label": "pass actually played"})
        return {
            "atFrame": self.frame,
            "ballCarrier": self.carrier_id,
            "options": [t for t in self.teammates if t != self.recipient_id],
            "lines": lines,
            "legend": legend,
        }


def positions_at(frames: pd.DataFrame, period: int, frame: int) -> pd.DataFrame:
    """Every tracked object at one frame."""
    return frames[(frames.period == period) & (frames.frame == frame)]


def describe_moment(
    snapshot: pd.DataFrame,
    *,
    period: int,
    frame: int,
    carrier_id: str | None,
    carrier_team: str | None,
    recipient_id: str | None,
    evaluation: str | None,
    kind: str,
) -> Moment:
    """Build a :class:`Moment` from one frame of tracking.

    ``snapshot`` is the output of :func:`positions_at`: one row per tracked
    object. Objects whose position is missing are excluded rather than
    defaulted, so a gap in tracking shows as a smaller set, not a phantom
    player on the centre spot.
    """
    moment = Moment(
        frame=frame,
        period=period,
        carrier_id=carrier_id,
        carrier_team=carrier_team,
        recipient_id=recipient_id,
        evaluation=evaluation,
        kind=kind,
    )

    players = snapshot[(snapshot.object_id != "BALL") & snapshot.x.notna() & snapshot.y.notna()]
    if carrier_id is None or carrier_team is None or players.empty:
        return moment

    carrier_rows = players[players.object_id == carrier_id]
    if carrier_rows.empty:
        return moment
    origin = (
        float(carrier_rows.x.to_numpy(dtype=float)[0]),
        float(carrier_rows.y.to_numpy(dtype=float)[0]),
    )

    mates = players[(players.team_id == carrier_team) & (players.object_id != carrier_id)]
    foes = players[players.team_id != carrier_team]

    moment.teammates = mates.object_id.tolist()
    moment.opponents = foes.object_id.tolist()

    opponent_points: list[tuple[float, float]] = list(
        zip(
            foes.x.to_numpy(dtype=float).tolist(),
            foes.y.to_numpy(dtype=float).tolist(),
            strict=True,
        )
    )
    moment.nearest_opponent_m = geometry.nearest_distance(origin, opponent_points)

    mate_ids = [str(i) for i in mates.object_id.tolist()]
    mate_x = mates.x.to_numpy(dtype=float).tolist()
    mate_y = mates.y.to_numpy(dtype=float).tolist()
    for mate_id, tx, ty in zip(mate_ids, mate_x, mate_y, strict=True):
        target = (tx, ty)
        moment.distances_m[mate_id] = geometry.distance(origin, target)
        moment.lane_opponents[mate_id] = geometry.opponents_in_lane(
            origin,
            target,
            opponent_points,
            corridor_half_width=LANE_HALF_WIDTH_M,
        )

    return moment


def pass_events(events: pd.DataFrame, period: int, lo: int, hi: int) -> pd.DataFrame:
    """Passes inside a frame window that name both a passer and a recipient."""
    window = events[
        (events.period == period)
        & (events.frame >= lo)
        & (events.frame <= hi)
        & events.player_id.notna()
        & events.recipient_id.notna()
    ]
    return window.sort_values("frame")


def context_table(moment: Moment, names: dict[str, str]) -> pd.DataFrame:
    """Per-teammate context at the moment, as a table for the side panel."""
    rows = [
        {
            "teammate": names.get(object_id, object_id),
            "distance_m": round(moment.distances_m[object_id], 1),
            "opponents_in_lane": moment.lane_opponents.get(object_id, np.nan),
            "received": object_id == moment.recipient_id,
        }
        for object_id in moment.teammates
    ]
    table = pd.DataFrame(rows)
    if table.empty:
        return table
    return table.sort_values(["opponents_in_lane", "distance_m"]).reset_index(drop=True)


__all__ = [
    "LANE_HALF_WIDTH_M",
    "Moment",
    "context_table",
    "describe_moment",
    "pass_events",
    "positions_at",
]
