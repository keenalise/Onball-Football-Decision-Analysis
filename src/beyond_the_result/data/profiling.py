"""Measuring what is actually in the downloaded corpus.

Every number this module produces is computed from files on disk. Nothing is
taken from a publication, estimated, or carried over from a previous run. The
results feed the tables in ``docs/datasets/`` and the limitations sections of the
research documents.

Two measurements matter most:

* :func:`profile_statsbomb_360` - how much data there is.
* :func:`measure_visibility` - how much of the pitch the freeze frames actually
  show, which bounds what the counterfactual action menu can ever know.
"""

from __future__ import annotations

import statistics
from collections import Counter, defaultdict
from dataclasses import dataclass, field
from typing import Any

from beyond_the_result.data import statsbomb as sb


@dataclass
class CompetitionProfile:
    """Measured contents of one competition-season."""

    competition: str
    season: str
    gender: str
    matches: int = 0
    events: int = 0
    on_ball: int = 0
    shots: int = 0
    frames: int = 0
    visible_players: list[int] = field(default_factory=list, repr=False)

    @property
    def mean_visible(self) -> float:
        return statistics.mean(self.visible_players) if self.visible_players else 0.0

    @property
    def pct_frames_below_16(self) -> float:
        if not self.visible_players:
            return 0.0
        return 100 * sum(v < 16 for v in self.visible_players) / len(self.visible_players)

    def as_dict(self) -> dict[str, Any]:
        return {
            "competition": self.competition,
            "season": self.season,
            "gender": self.gender,
            "matches": self.matches,
            "events": self.events,
            "on_ball": self.on_ball,
            "shots": self.shots,
            "frames": self.frames,
            "mean_visible": round(self.mean_visible, 2),
            "pct_frames_below_16": round(self.pct_frames_below_16, 1),
        }


@dataclass
class CorpusProfile:
    """Result of a full pass over the StatsBomb 360 corpus."""

    competitions: list[CompetitionProfile]
    excluded_corrupt: list[str]
    excluded_by_policy: list[str]

    @property
    def totals(self) -> dict[str, int]:
        return {
            k: sum(getattr(c, k) for c in self.competitions)
            for k in ("matches", "events", "on_ball", "shots", "frames")
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows": [c.as_dict() for c in self.competitions],
            "totals": self.totals,
            "excluded_corrupt": self.excluded_corrupt,
            "excluded_by_policy": self.excluded_by_policy,
        }


def profile_statsbomb_360(*, include_excluded: bool = False) -> CorpusProfile:
    """Measure the corpus one match at a time.

    Matches whose 360 file is corrupt are excluded and reported, never repaired.
    """
    inventory = sb.load_match_inventory(include_excluded=include_excluded)
    by_key: dict[tuple[str, str, str], CompetitionProfile] = {}
    corrupt: list[str] = []

    for match in inventory:
        key = (match.competition, match.season, match.gender)
        profile = by_key.setdefault(key, CompetitionProfile(*key))

        events = sb.load_events(match.match_id)
        try:
            frames = sb.load_frames(match.match_id)
        except sb.CorruptFrameFileError:
            corrupt.append(f"{match.match_id} ({match.competition_season})")
            continue

        types = Counter(e["type"]["name"] for e in events)
        profile.matches += 1
        profile.events += len(events)
        profile.on_ball += sum(types[t] for t in sb.ON_BALL_TYPES)
        profile.shots += types["Shot"]
        profile.frames += len(frames)
        profile.visible_players.extend(sb.count_visible_players(f) for f in frames)

    competitions = sorted(
        (c for c in by_key.values() if c.matches),
        key=lambda c: -c.matches,
    )
    policy = [f"{k} - {v}" for k, v in sb.EXCLUDED_COMPETITIONS.items()]
    return CorpusProfile(competitions, corrupt, [] if include_excluded else policy)


@dataclass
class VisibilityStats:
    """How much of the opposition the freeze frames reveal, for one group."""

    label: str
    on_ball: int = 0
    framed: int = 0
    opponents: list[int] = field(default_factory=list, repr=False)

    @property
    def pct_framed(self) -> float:
        return 100 * self.framed / self.on_ball if self.on_ball else 0.0

    @property
    def mean_opponents(self) -> float:
        return statistics.mean(self.opponents) if self.opponents else 0.0

    @property
    def pct_below_6(self) -> float:
        if not self.opponents:
            return 0.0
        return 100 * sum(o < 6 for o in self.opponents) / len(self.opponents)

    @property
    def pct_all_11(self) -> float:
        if not self.opponents:
            return 0.0
        return 100 * sum(o >= 11 for o in self.opponents) / len(self.opponents)

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "on_ball": self.on_ball,
            "framed": self.framed,
            "pct_framed": round(self.pct_framed, 1),
            "mean_opponents": round(self.mean_opponents, 2),
            "pct_below_6": round(self.pct_below_6, 1),
            "pct_all_11": round(self.pct_all_11, 1),
        }


@dataclass
class VisibilityReport:
    overall: VisibilityStats
    by_gender: list[VisibilityStats]
    by_competition: list[VisibilityStats]
    skipped: list[str]

    def as_dict(self) -> dict[str, Any]:
        return {
            "overall": self.overall.as_dict(),
            "by_gender": [s.as_dict() for s in self.by_gender],
            "by_competition": [s.as_dict() for s in self.by_competition],
            "skipped": self.skipped,
        }


def measure_visibility() -> VisibilityReport:
    """Measure opponent visibility across every on-ball action in the corpus.

    This bounds the whole project: the feasible action set can only be built from
    players the camera saw. Results are broken down by gender because coverage
    differs systematically, which confounds any cross-gender comparison.
    """
    overall = VisibilityStats("ALL")
    by_gender: dict[str, VisibilityStats] = {}
    by_comp: dict[str, VisibilityStats] = defaultdict(lambda: VisibilityStats(""))
    skipped: list[str] = []

    for match in sb.load_match_inventory():
        events = sb.load_events(match.match_id)
        try:
            frames = sb.load_frame_index(match.match_id)
        except sb.CorruptFrameFileError:
            skipped.append(match.match_id)
            continue

        gender = by_gender.setdefault(match.gender, VisibilityStats(match.gender))
        comp = by_comp[match.competition_season]
        comp.label = match.competition_season

        for _event, frame in sb.iter_on_ball_actions(events, frames):
            for bucket in (overall, gender, comp):
                bucket.on_ball += 1
            if frame is None:
                continue
            n_opp = sb.count_visible_opponents(frame)
            for bucket in (overall, gender, comp):
                bucket.framed += 1
                bucket.opponents.append(n_opp)

    return VisibilityReport(
        overall=overall,
        by_gender=sorted(by_gender.values(), key=lambda s: s.label),
        by_competition=sorted(by_comp.values(), key=lambda s: -s.on_ball),
        skipped=skipped,
    )
