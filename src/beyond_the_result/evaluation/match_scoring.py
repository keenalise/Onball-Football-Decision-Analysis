"""Score every decision in one match with the saved models.

The match goes through the same menu construction and feature extraction as the
candidate dataset, so a corpus match gets the scores it has in the `DQ` tables.

**Player names appear only in the output, joined after scoring** (AGENTS.md
§2.4). They identify a decision for someone reviewing the match. A match is far
too few decisions to rate a player: split-half reliability is 0.247 even at 50+
actions, so nothing here aggregates by player.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from beyond_the_result.config import paths
from beyond_the_result.data import identity as ident
from beyond_the_result.data import splits as split_mod
from beyond_the_result.data import statsbomb as sb
from beyond_the_result.data.build import match_candidates
from beyond_the_result.data.labels import iter_outcomes
from beyond_the_result.data.splits import Split
from beyond_the_result.features.action_menu import restart_type
from beyond_the_result.models.bundle import DecisionQualityModels
from beyond_the_result.models.decision_quality import DecisionQualityReport, summarise

_KEYS = ["match_id", "event_id"]

#: What a reader must know before using scores from each split.
SPLIT_NOTES: dict[Split, str] = {
    Split.TRAIN: "the models learned from this match, so treat its scores with extra caution",
    Split.VALIDATION: "the models did not learn from this match, but it helped choose between them",
    Split.TEST_IN_DOMAIN: "the models never saw this match, so it is a fair test",
    Split.TEST_CROSS_DOMAIN: (
        "the models never saw this match, but they learned only from men's football "
        "and overestimate pass success here; do not compare with men's matches"
    ),
    Split.EXCLUDED: "not used in the study; the scores are unvalidated",
}


class MatchInputError(RuntimeError):
    """The requested match cannot be scored."""


@dataclass
class MatchInput:
    """One match's raw data, from the corpus or from supplied files."""

    match: sb.MatchRef
    events: list[dict[str, Any]]
    frames: dict[str, dict[str, Any]]
    note: str


@dataclass
class ScoredMatch:
    """Scores for one match."""

    #: One row per played action.
    decisions: pd.DataFrame
    #: One row per option, played or not.
    options: pd.DataFrame
    summary: DecisionQualityReport
    decisions_without_frame: int
    decisions_without_played_option: int


def _note_for(match: sb.MatchRef) -> str:
    split = split_mod.SPLIT_ASSIGNMENT.get(match.competition_season)
    return SPLIT_NOTES[split] if split else "outside the study; the scores are unvalidated"


def load_corpus_match(match_id: str) -> MatchInput:
    """A match from the downloaded StatsBomb corpus."""
    inventory = sb.load_match_inventory(include_excluded=True)
    match = next((m for m in inventory if m.match_id == match_id), None)
    if match is None:
        raise MatchInputError(f"match {match_id} is not in the downloaded corpus")
    return MatchInput(
        match=match,
        events=sb.load_events(match_id),
        frames=sb.load_frame_index(match_id),
        note=_note_for(match),
    )


def load_match_files(events_path: Path, frames_path: Path) -> MatchInput:
    """A match from StatsBomb-format event and 360 files.

    The 360 file is required: without it a menu holds no teammates, and `DQ`
    would compare a pass against little more than empty space.
    """
    loaded: list[Any] = []
    for path in (events_path, frames_path):
        try:
            loaded.append(json.loads(path.read_text()))
        except (OSError, ValueError) as exc:
            raise MatchInputError(f"cannot read {path}: {exc}") from exc
    events, frames = loaded
    match_id = events_path.stem
    known = {m.match_id: m for m in sb.load_match_inventory(include_excluded=True)} if (
        paths.statsbomb / "match_inventory.json"
    ).is_file() else {}
    match = known.get(match_id) or sb.MatchRef(
        match_id=match_id, competition="unknown", season="", gender="unknown"
    )
    index = {f["event_uuid"]: f for f in frames}
    if not any(e["id"] in index for e in events):
        raise MatchInputError(
            f"no 360 frame in {frames_path} belongs to an event in {events_path}; "
            "are they from the same match?"
        )
    return MatchInput(match=match, events=events, frames=index, note=_note_for(match))


def score_match(source: MatchInput, models: DecisionQualityModels) -> ScoredMatch:
    """Score every on-ball decision in one match."""
    candidates = match_candidates(source.match, source.events, source.frames, models.menu)
    if candidates.empty:
        raise MatchInputError(f"match {source.match.match_id} has no on-ball actions")

    scored = models.score(candidates)
    options = scored.merge(
        candidates[
            [*_KEYS, "candidate_index", "origin_x", "origin_y", "target_x", "target_y",
             "has_frame", "n_visible_opponents"]
        ],
        on=[*_KEYS, "candidate_index"],
        how="left",
        validate="one_to_one",
    )

    menu_size = options.groupby(_KEYS, sort=False).size().rename("menu_size").reset_index()
    context = pd.DataFrame(
        [
            {
                "event_id": e["id"],
                "period": e.get("period"),
                "minute": e.get("minute"),
                "second": e.get("second"),
                "restart": restart_type(e),
            }
            for e in source.events
        ]
    )
    identities = pd.DataFrame(
        [i.as_dict() for i in ident.iter_identities(source.events, source.match.match_id)],
        columns=[*_KEYS, *ident.IDENTITY_COLUMNS],
    )
    # What happened is joined after scoring, like the names: it must not affect a score.
    outcomes = pd.DataFrame(
        [o.as_dict() for o in iter_outcomes(source.events, source.match.match_id)]
    )[[*_KEYS, "success", "end_x", "end_y"]]
    played = (
        options[options["observed"]]
        .merge(menu_size, on=_KEYS, how="left", validate="one_to_one")
        .merge(context, on="event_id", how="left", validate="one_to_one")
        .merge(identities, on=_KEYS, how="left", validate="one_to_one")
        .merge(outcomes, on=_KEYS, how="left", validate="one_to_one")
    )
    leading = ["match_id", "event_id", "period", "minute", "second", "team_name",
               "player_name", "position", "action_type", "dq", "q_value",
               "reference_value", "p_success"]
    played = played[
        [*leading, *(c for c in played.columns if c not in {*leading, "observed"})]
    ]

    has_frame = candidates.groupby(_KEYS, sort=False)["has_frame"].first()
    return ScoredMatch(
        decisions=played,
        options=options,
        summary=summarise(
            scored,
            mode=models.config.reference_mode,
            retain_policy=models.suite.retain.as_dict(),
            turnover=models.config.turnover.as_dict(),
        ),
        decisions_without_frame=int((~has_frame).sum()),
        decisions_without_played_option=len(menu_size) - len(played),
    )
