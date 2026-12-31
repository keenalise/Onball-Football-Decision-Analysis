"""Construction of the feasible action set A(s).

This is the research. Every design choice here propagates into every reported
number, so each is a named parameter on :class:`MenuConfig` and an ablation axis
(MODEL_RESEARCH.md §12.4) rather than a constant buried in the code.

The decision a player faces is modelled as a choice among four action types:

    PASS    to a visible teammate, or into open space
    SHOOT   always available
    CARRY   to a reachable destination
    RETAIN  keep the ball where it is

Two rules govern the construction, both of which exist to prevent leakage:

1. **The action actually played is built exactly like every other candidate.**
   If the chosen action carried a field the alternatives lacked, a model could
   identify it trivially and the whole exercise would be circular
   (AGENTS.md §2.4, MODEL_RESEARCH.md §7.5).
2. **Nothing observed after the action may enter a candidate.** The outcome, the
   eventual receiver, and any possession-level aggregate are all forbidden.

Candidates carry an ``observed`` flag marking which one actually happened. That
flag is a *label*, used for training the selection model and never as a feature.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Any

from beyond_the_result.features import geometry as geo
from beyond_the_result.features.geometry import Point


class ActionType(StrEnum):
    PASS = "pass"
    SHOOT = "shoot"
    CARRY = "carry"
    RETAIN = "retain"


#: Dead-ball starts, by StatsBomb's pass and shot types. Known before the action.
RESTARTS: frozenset[str] = frozenset(
    {"Kick Off", "Throw-in", "Goal Kick", "Corner", "Free Kick", "Penalty"}
)

#: Options the laws of the game rule out at every restart: the taker may not
#: touch the ball twice, so it can be neither carried nor kept.
IMPOSSIBLE_AT_RESTART: frozenset[ActionType] = frozenset({ActionType.CARRY, ActionType.RETAIN})


@dataclass(frozen=True)
class MenuConfig:
    """Parameters governing how the candidate menu is built.

    Defaults are deliberate but not sacred; each is an ablation axis.
    """

    #: Include every visible teammate as a pass target.
    include_teammate_passes: bool = True
    #: Add a coarse grid of open-space pass destinations.
    include_space_passes: bool = True
    #: Spacing of the open-space grid, in StatsBomb units.
    space_grid_step: float = 20.0
    #: Only keep open-space destinations at least this far from any player, so
    #: they represent genuine space rather than duplicating a teammate pass.
    space_min_player_distance: float = 8.0
    #: Drop open-space destinations further than this from the ball. Without a
    #: limit the grid contributes candidates the player could not realistically
    #: reach (a 90-unit pass into the far corner), which inflates the menu with
    #: options no reference policy would ever select.
    space_max_distance: float = 40.0
    #: Carry destinations are sampled at these distances along a few bearings.
    carry_distances: tuple[float, ...] = (5.0, 12.0)
    #: Bearings for carry candidates, in radians relative to the goal direction.
    carry_bearings: tuple[float, ...] = (-0.785, 0.0, 0.785)
    #: Include the shoot option only inside this distance from goal. Beyond it a
    #: shot is not a realistic alternative and would distort the reference policy.
    max_shot_distance: float = 40.0
    #: Half-width of the passing corridor used for lane occupancy.
    corridor_half_width: float = 3.0
    #: Soft cap on candidates per decision. It bounds only the open-space grid:
    #: structural candidates (every visible teammate, the shot, the carries and
    #: retain) always survive, because dropping a real teammate would remove a
    #: genuinely available option and bias the reference policy.
    max_candidates: int = 40
    #: Leave out options the laws forbid at a dead ball. False reproduces the
    #: menus used before 31 December 2026.
    respect_restarts: bool = True


@dataclass(frozen=True)
class Candidate:
    """One option available to the player, real or hypothetical."""

    action_type: ActionType
    target: Point
    #: True for the candidate corresponding to the action actually played.
    #: A LABEL, never a feature.
    observed: bool = False
    #: Index into the frame's teammate list, when the target is a teammate.
    teammate_index: int | None = None
    #: False when the target lies outside the camera's visible area, i.e. the
    #: destination was never actually observed. Carried forward as an explicit
    #: uncertainty feature (MODEL_RESEARCH.md §7.3).
    target_visible: bool = True


@dataclass(frozen=True)
class PlayerSnapshot:
    """One player in a freeze frame."""

    location: Point
    teammate: bool
    actor: bool
    keeper: bool


@dataclass(frozen=True)
class DecisionState:
    """Everything known at the instant of a decision.

    Deliberately contains no outcome information and no player identity.
    """

    match_id: str
    event_id: str
    #: Where the ball is.
    origin: Point
    #: Players the camera saw, actor included.
    players: tuple[PlayerSnapshot, ...]
    #: Polygon of the observed region; empty when unavailable.
    visible_area: tuple[Point, ...] = ()
    #: Contextual, all knowable before the action.
    play_pattern: str = "Regular Play"
    under_pressure: bool = False
    period: int = 1
    minute: int = 0
    position: str = ""
    #: Kind of dead ball the action starts from; None in open play. Not a feature.
    restart: str | None = None
    #: The action that was actually played, used only to mark `observed`.
    observed_type: ActionType | None = None
    observed_target: Point | None = None

    @property
    def teammates(self) -> list[PlayerSnapshot]:
        return [p for p in self.players if p.teammate and not p.actor]

    @property
    def opponents(self) -> list[PlayerSnapshot]:
        return [p for p in self.players if not p.teammate]

    @property
    def opponent_locations(self) -> list[Point]:
        return [p.location for p in self.opponents]

    @property
    def n_visible_opponents(self) -> int:
        return len(self.opponents)

    @property
    def n_visible_teammates(self) -> int:
        return len(self.teammates)

    @property
    def has_frame(self) -> bool:
        """False when no 360 freeze frame was available for this action."""
        return bool(self.players)


def _is_visible(point: Point, polygon: tuple[Point, ...]) -> bool:
    """A point is treated as visible when no polygon is available.

    This is the permissive choice, and it is recorded as such: with no polygon
    there is no evidence either way, and flagging everything invisible would
    discard 360-less actions that are otherwise usable. Downstream models get
    ``has_frame`` so the two cases remain distinguishable.
    """
    if not polygon:
        return True
    return geo.in_polygon(point, list(polygon))


def _space_targets(state: DecisionState, cfg: MenuConfig) -> list[Point]:
    """Grid points representing open space, excluding those near any player."""
    occupied = [p.location for p in state.players]
    step = cfg.space_grid_step
    targets: list[Point] = []
    x = step
    while x < geo.PITCH_LENGTH:
        y = step
        while y < geo.PITCH_WIDTH:
            point = (x, y)
            reach = geo.distance(point, state.origin)
            if 1.0 < reach <= cfg.space_max_distance and all(
                geo.distance(point, o) >= cfg.space_min_player_distance for o in occupied
            ):
                targets.append(point)
            y += step
        x += step
    return targets


def _carry_targets(state: DecisionState, cfg: MenuConfig) -> list[Point]:
    """Reachable carry destinations, fanned towards the attacking goal."""
    bearing_to_goal = geo.direction(state.origin, geo.GOAL_CENTRE)
    out: list[Point] = []
    for dist in cfg.carry_distances:
        for offset in cfg.carry_bearings:
            angle = bearing_to_goal + offset
            target = geo.clamp_to_pitch(
                (
                    state.origin[0] + dist * math.cos(angle),
                    state.origin[1] + dist * math.sin(angle),
                )
            )
            out.append(target)
    return out


def _is_legal(candidate: Candidate, restart: str | None) -> bool:
    """Whether the laws of the game allow this option from this dead ball."""
    if restart is None:
        return True
    if restart == "Throw-in" and candidate.action_type is ActionType.SHOOT:
        return False  # a goal cannot be scored directly from a throw-in
    return candidate.action_type not in IMPOSSIBLE_AT_RESTART


def restart_type(event: dict[str, Any]) -> str | None:
    """The kind of dead ball an event starts from, or None in open play."""
    for key in ("pass", "shot"):
        name = event.get(key, {}).get("type", {}).get("name")
        if name in RESTARTS:
            return str(name)
    return None


def _closest_index(target: Point, candidates: list[Candidate]) -> int | None:
    """Index of the candidate whose target is nearest to ``target``."""
    if not candidates:
        return None
    distances = [geo.distance(target, c.target) for c in candidates]
    return min(range(len(distances)), key=distances.__getitem__)


def build_menu(state: DecisionState, cfg: MenuConfig | None = None) -> list[Candidate]:
    """Build the feasible action set for one decision.

    The candidate matching the played action is marked ``observed=True``. It is
    constructed by the same code path as every alternative; the flag is attached
    afterwards by nearest-target matching, so no structural difference exists
    between the played action and the others.
    """
    cfg = cfg or MenuConfig()
    candidates: list[Candidate] = []

    if cfg.include_teammate_passes:
        for i, mate in enumerate(state.teammates):
            candidates.append(
                Candidate(
                    action_type=ActionType.PASS,
                    target=mate.location,
                    teammate_index=i,
                    target_visible=True,  # a visible teammate is by definition seen
                )
            )

    if cfg.include_space_passes:
        for target in _space_targets(state, cfg):
            candidates.append(
                Candidate(
                    action_type=ActionType.PASS,
                    target=target,
                    target_visible=_is_visible(target, state.visible_area),
                )
            )

    if geo.distance_to_goal(state.origin) <= cfg.max_shot_distance:
        candidates.append(Candidate(action_type=ActionType.SHOOT, target=geo.GOAL_CENTRE))

    for target in _carry_targets(state, cfg):
        candidates.append(
            Candidate(
                action_type=ActionType.CARRY,
                target=target,
                target_visible=_is_visible(target, state.visible_area),
            )
        )

    candidates.append(Candidate(action_type=ActionType.RETAIN, target=state.origin))
    if cfg.respect_restarts:
        candidates = [c for c in candidates if _is_legal(c, state.restart)]

    # Trimming applies ONLY to the open-space grid. Structural candidates --
    # every visible teammate, the shot, the carries, retain -- always survive,
    # because dropping a real teammate would remove a genuinely available option
    # and bias the reference policy. Structural candidates are naturally bounded
    # at ~19 (<=11 teammates + shot + 6 carries + retain), so memory stays
    # predictable without a hard overall cap.
    structural = [
        c
        for c in candidates
        if c.action_type is not ActionType.PASS or c.teammate_index is not None
    ]
    space = [c for c in candidates if c.action_type is ActionType.PASS and c.teammate_index is None]
    room = max(0, cfg.max_candidates - len(structural))
    if len(space) > room:
        # Keep the space candidates closest to goal: the most threatening, and
        # the ones a player would plausibly consider.
        space.sort(key=lambda c: geo.distance_to_goal(c.target))
        space = space[:room]
    candidates = structural + space

    candidates = _mark_observed(state, candidates)
    return candidates


def _mark_observed(state: DecisionState, candidates: list[Candidate]) -> list[Candidate]:
    """Flag the candidate that corresponds to the action actually played."""
    if state.observed_type is None or state.observed_target is None:
        return candidates
    same_type = [c for c in candidates if c.action_type is state.observed_type]
    if not same_type:
        return candidates
    local = _closest_index(state.observed_target, same_type)
    if local is None:
        return candidates
    chosen = same_type[local]
    return [
        Candidate(
            action_type=c.action_type,
            target=c.target,
            observed=(c is chosen),
            teammate_index=c.teammate_index,
            target_visible=c.target_visible,
        )
        for c in candidates
    ]


@dataclass
class MenuStats:
    """Aggregate statistics over many menus, for reporting and sanity checks."""

    n_decisions: int = 0
    n_candidates: int = 0
    n_with_observed: int = 0
    by_type: dict[str, int] = field(default_factory=dict)

    def update(self, candidates: list[Candidate]) -> None:
        self.n_decisions += 1
        self.n_candidates += len(candidates)
        if any(c.observed for c in candidates):
            self.n_with_observed += 1
        for c in candidates:
            self.by_type[c.action_type.value] = self.by_type.get(c.action_type.value, 0) + 1

    @property
    def mean_candidates(self) -> float:
        return self.n_candidates / self.n_decisions if self.n_decisions else 0.0

    @property
    def observed_match_rate(self) -> float:
        return self.n_with_observed / self.n_decisions if self.n_decisions else 0.0


def state_from_event(
    event: dict[str, Any],
    frame: dict[str, Any] | None,
    match_id: str,
) -> DecisionState:
    """Build a :class:`DecisionState` from a StatsBomb event and its freeze frame.

    Returns a state with ``players=()`` when no frame is available; callers can
    detect that via :attr:`DecisionState.has_frame` and decide whether to use it.
    """
    players: list[PlayerSnapshot] = []
    visible: tuple[Point, ...] = ()
    if frame is not None:
        for p in frame.get("freeze_frame", []):
            loc = p.get("location")
            if not loc or len(loc) < 2:
                continue
            players.append(
                PlayerSnapshot(
                    location=(float(loc[0]), float(loc[1])),
                    teammate=bool(p.get("teammate")),
                    actor=bool(p.get("actor")),
                    keeper=bool(p.get("keeper")),
                )
            )
        visible = tuple(geo.parse_visible_area(frame.get("visible_area")))

    loc = event.get("location") or [0.0, 0.0]
    origin = (float(loc[0]), float(loc[1]))

    type_name = event["type"]["name"]
    observed_type, observed_target = _observed_action(event, type_name, origin)

    return DecisionState(
        match_id=match_id,
        event_id=event["id"],
        origin=origin,
        players=tuple(players),
        visible_area=visible,
        play_pattern=event.get("play_pattern", {}).get("name", "Regular Play"),
        under_pressure=bool(event.get("under_pressure")),
        period=int(event.get("period", 1)),
        minute=int(event.get("minute", 0)),
        position=event.get("position", {}).get("name", ""),
        restart=restart_type(event),
        observed_type=observed_type,
        observed_target=observed_target,
    )


def _observed_action(
    event: dict[str, Any], type_name: str, origin: Point
) -> tuple[ActionType | None, Point | None]:
    """Map a StatsBomb event onto (action type, destination).

    Only pre-action information is read: the *destination* of a pass is where the
    player aimed, which is knowable at decision time. The pass *outcome* is not
    read here and must never be.
    """
    if type_name == "Pass":
        end = event.get("pass", {}).get("end_location")
        if end and len(end) >= 2:
            return ActionType.PASS, (float(end[0]), float(end[1]))
        return ActionType.PASS, None
    if type_name == "Shot":
        return ActionType.SHOOT, geo.GOAL_CENTRE
    if type_name == "Carry":
        end = event.get("carry", {}).get("end_location")
        if end and len(end) >= 2:
            return ActionType.CARRY, (float(end[0]), float(end[1]))
        return ActionType.CARRY, origin
    if type_name == "Dribble":
        # A dribble is a carry past an opponent; modelled as a short carry.
        return ActionType.CARRY, origin
    return None, None
