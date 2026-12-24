"""Readers for everything the demonstration GUI displays.

**This module contains no modelling.** It reads artefacts the pipeline already
wrote — JSON reports, scored Parquet tables, checkpoints — and returns plain
Python. AGENTS.md's separation holds: the GUI is a view over the research code,
never a second copy of it.

Two rules shape every function here.

**Nothing is fabricated.** If an artefact is absent, the reader returns ``None``
or an empty :class:`Artefact` carrying the command that produces it, and the
page says so. A dashboard that invents a plausible number to fill a panel is
worse than one with a gap, because the gap is honest.

**Nothing expensive runs on the interaction path.** The scored tables total
239 MB and the full pipeline takes ~25 minutes to fit. Every reader is designed
to be wrapped in Streamlit's cache by :mod:`beyond_the_result.gui.cache`, and
the large tables are read column-projected and filtered at the Parquet layer so
a page never pulls 3.5M rows to show one match.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd

from beyond_the_result.config import paths

#: Splits the GUI can show, in the order a reader should meet them.
SPLITS: tuple[str, ...] = ("validation", "test_in_domain", "test_cross_domain")

#: Human-readable names, since "test_cross_domain" means nothing to a visitor.
SPLIT_LABELS: dict[str, str] = {
    "validation": "Validation (Ligue 1 22/23)",
    "test_in_domain": "Test — in-domain (Euro 2024, Bundesliga 23/24)",
    "test_cross_domain": "Test — cross-domain (women's football)",
}

#: Which script regenerates each artefact, so a missing-file message can tell
#: the reader what to run instead of just reporting absence.
PRODUCED_BY: dict[str, str] = {
    "baselines": "uv run python scripts/train_baselines.py",
    "set_models": "uv run python scripts/train_set_models.py",
    "decision_quality": "uv run python scripts/build_decision_quality.py",
    "ablations": "uv run python scripts/run_ablations.py",
    "component_ablations": "uv run python scripts/run_component_ablations.py",
    "cross_domain": "uv run python scripts/run_cross_domain.py",
    "figures": "uv run python scripts/make_figures.py",
    "candidates": "uv run python scripts/build_dataset.py",
    "player_sets": "uv run python scripts/build_player_sets.py",
}


@dataclass(frozen=True)
class Artefact:
    """A report the GUI wanted, and what happened when it looked for it."""

    key: str
    path: Path
    data: dict[str, Any] | None = None

    @property
    def available(self) -> bool:
        return self.data is not None

    @property
    def how_to_build(self) -> str:
        return PRODUCED_BY.get(self.key, "see README.md")

    def missing_message(self) -> str:
        return (
            f"`{self.path.name}` has not been produced yet. "
            f"Run `{self.how_to_build}` to generate it."
        )


def _read_json(key: str, path: Path) -> Artefact:
    if not path.is_file():
        return Artefact(key=key, path=path, data=None)
    try:
        return Artefact(key=key, path=path, data=json.loads(path.read_text()))
    except json.JSONDecodeError:
        # A truncated report is a missing report, not a crash. It happens when a
        # run is interrupted mid-write.
        return Artefact(key=key, path=path, data=None)


# --------------------------------------------------------------------------- #
# Reports
# --------------------------------------------------------------------------- #


def load_baselines() -> Artefact:
    return _read_json("baselines", paths.reports / "baselines" / "baseline_results.json")


def load_xt_grid() -> Artefact:
    return _read_json("baselines", paths.reports / "baselines" / "xt_grid.json")


def load_set_models() -> Artefact:
    return _read_json("set_models", paths.reports / "set_models" / "set_model_results.json")


def load_decision_quality() -> Artefact:
    return _read_json(
        "decision_quality", paths.reports / "decision_quality" / "decision_quality.json"
    )


def load_ablations() -> Artefact:
    return _read_json("ablations", paths.reports / "ablations" / "ablations.json")


def load_component_ablations() -> Artefact:
    return _read_json(
        "component_ablations", paths.reports / "ablations" / "component_ablations.json"
    )


def load_cross_domain() -> Artefact:
    return _read_json("cross_domain", paths.reports / "cross_domain" / "cross_domain.json")


def load_build_manifest(name: str) -> Artefact:
    return _read_json(name, paths.metadata / f"{name}.json")


# --------------------------------------------------------------------------- #
# Scored tables
# --------------------------------------------------------------------------- #


def played_table_path(split: str) -> Path:
    """Per-decision table: the action actually played, with identity attached."""
    return paths.reports / "decision_quality" / f"dq_played_{split}.parquet"


def scored_table_path(split: str) -> Path:
    """Per-candidate table: every option on every menu."""
    return paths.reports / "decision_quality" / f"dq_{split}.parquet"


def load_played(split: str, columns: list[str] | None = None) -> pd.DataFrame | None:
    """Played actions for one split, or None when the table is absent."""
    path = played_table_path(split)
    if not path.is_file():
        return None
    return pd.read_parquet(path, columns=columns)


def load_menu(split: str, match_id: str, event_id: str) -> pd.DataFrame | None:
    """Every candidate of one decision.

    Filtered at the Parquet layer, so showing one menu reads a few rows rather
    than the 124 MB the cross-domain table occupies.
    """
    path = scored_table_path(split)
    if not path.is_file():
        return None
    import pyarrow.dataset as ds

    dataset = ds.dataset(path, format="parquet")
    table = dataset.filter(
        (ds.field("match_id") == match_id) & (ds.field("event_id") == event_id)
    ).to_table()
    return table.to_pandas() if table.num_rows else None


def load_player_set(match_id: str, event_id: str) -> dict[str, Any] | None:
    """The freeze-frame players for one decision, for the pitch view."""
    root = paths.processed / "player_sets"
    if not root.exists():
        return None
    import pyarrow.dataset as ds

    dataset = ds.dataset(root, format="parquet", partitioning="hive")
    table = dataset.filter(
        (ds.field("match_id") == match_id) & (ds.field("event_id") == event_id)
    ).to_table(
        columns=[
            "origin_x",
            "origin_y",
            "n_players",
            "player_x",
            "player_y",
            "player_teammate",
            "player_actor",
            "player_keeper",
        ]
    )
    if not table.num_rows:
        return None
    row = table.to_pylist()[0]
    return row


# --------------------------------------------------------------------------- #
# Corpus metadata
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class MatchRow:
    """One match, as a picker needs it."""

    match_id: str
    label: str
    competition: str
    date: str


def load_match_index() -> dict[str, MatchRow]:
    """Readable match labels keyed by id.

    Returns an empty mapping when the corpus is absent, so a GUI run against
    reports alone degrades to raw ids rather than failing.
    """
    try:
        from beyond_the_result.data import statsbomb as sb

        inventory = sb.load_match_inventory()
    except Exception:
        return {}
    out: dict[str, MatchRow] = {}
    for match in inventory:
        home = match.home or "?"
        away = match.away or "?"
        date = match.date or ""
        out[match.match_id] = MatchRow(
            match_id=match.match_id,
            label=f"{home} v {away}" + (f" · {date}" if date else ""),
            competition=match.competition,
            date=date,
        )
    return out


# --------------------------------------------------------------------------- #
# Pipeline status
# --------------------------------------------------------------------------- #


@dataclass
class StageStatus:
    """Whether one pipeline stage has produced its output."""

    name: str
    key: str
    present: bool
    detail: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {
            "stage": self.name,
            "ready": self.present,
            "detail": self.detail,
            "command": PRODUCED_BY.get(self.key, ""),
        }


@dataclass
class SystemStatus:
    """What the GUI found when it looked, so a page can say what is missing."""

    stages: list[StageStatus] = field(default_factory=list)

    @property
    def ready(self) -> int:
        return sum(1 for s in self.stages if s.present)

    @property
    def total(self) -> int:
        return len(self.stages)

    @property
    def all_ready(self) -> bool:
        return self.ready == self.total


def _directory_detail(path: Path) -> str:
    if not path.exists():
        return "not built"
    size = sum(f.stat().st_size for f in path.rglob("*") if f.is_file())
    return f"{size / 1e6:,.0f} MB"


def system_status() -> SystemStatus:
    """Inspect the filesystem for each stage's output.

    This drives the Overview page's status panel. It reports what is on disk —
    it does not run anything, and it never claims a stage is complete because a
    later stage happens to have an artefact.
    """
    candidates = paths.processed / "candidates"
    player_sets = paths.processed / "player_sets"
    stages = [
        StageStatus(
            "Raw corpus",
            "candidates",
            (paths.statsbomb / "events").exists(),
            _directory_detail(paths.statsbomb),
        ),
        StageStatus(
            "Candidate dataset",
            "candidates",
            candidates.exists(),
            _directory_detail(candidates),
        ),
        StageStatus(
            "Player-set table",
            "player_sets",
            player_sets.exists(),
            _directory_detail(player_sets),
        ),
        StageStatus("Baselines", "baselines", load_baselines().available),
        StageStatus("Set-model ladder", "set_models", load_set_models().available),
        StageStatus(
            "Decision quality", "decision_quality", load_decision_quality().available
        ),
        StageStatus("Ablations", "ablations", load_ablations().available),
        StageStatus("Cross-domain", "cross_domain", load_cross_domain().available),
    ]
    for stage in stages:
        if not stage.detail:
            stage.detail = "ready" if stage.present else "not built"
    return SystemStatus(stages=stages)
