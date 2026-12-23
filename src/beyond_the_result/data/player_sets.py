"""Per-decision player-set table: the substrate for set-based models.

The candidate table (``data/build.py``) stores *aggregates* of the freeze frame
-- ``opponents_in_lane``, ``nearest_opponent_at_target``, ``n_visible_opponents``.
Those are exactly the summaries a set encoder exists to avoid: MODEL_RESEARCH.md
§6.2 argues the decision state is a variable-size unordered **set** of players,
and any fixed-width summary of it throws away which players, and where.

So the set models need the players themselves. This module writes them as one
row per **decision** (not per candidate -- the set is shared by every candidate
of a decision, and duplicating ~17 players across a mean 16.69 candidates would
inflate the table by an order of magnitude for nothing).

Layout, partitioned by split exactly like the candidate table::

    data/processed/player_sets/
        split=train/part-0000.parquet
        ...

Three deliberate choices:

1. **Absolute pitch coordinates are stored, not relative ones.** Relative
   geometry depends on the *candidate* being scored, so it cannot be
   precomputed per decision. Keeping the table a faithful record of what the
   camera saw also makes the tokenisation (``models/tokens.py``) an ablation
   axis rather than a baked-in assumption.
2. **No player identity.** Same rule as everywhere else (AGENTS.md §2.4): a
   model that learns "elite players pass well" and then rates elite players
   highly is circular. Only location and the three role flags are kept.
3. **Absent players are absent, not zero-filled.** A decision with six visible
   opponents has a six-element list. Padding happens at tensor-build time with
   an explicit mask, so "unseen" never masquerades as "at the origin".
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pyarrow as pa
import pyarrow.dataset as ds

from beyond_the_result.config import paths
from beyond_the_result.data import splits as split_mod
from beyond_the_result.data import statsbomb as sb
from beyond_the_result.data.build import DEFAULT_BATCH_ROWS, _SplitWriter
from beyond_the_result.data.splits import Split
from beyond_the_result.features.action_menu import state_from_event

logger = logging.getLogger(__name__)

#: Rows here are decisions, not candidates, so batches can be larger than the
#: candidate table's without the flush size growing.
PLAYER_SET_BATCH_ROWS = DEFAULT_BATCH_ROWS

#: Explicit, hand-written schema for the same reason as ``build.SCHEMA``: a
#: change to what a player token may contain must be a deliberate edit here.
SCHEMA = pa.schema(
    [
        ("match_id", pa.string()),
        ("event_id", pa.string()),
        # Repeated from the candidate table on purpose: it lets the join be
        # verified rather than trusted. See `verify_join_consistency`.
        ("origin_x", pa.float32()),
        ("origin_y", pa.float32()),
        ("n_players", pa.int8()),
        ("player_x", pa.list_(pa.float32())),
        ("player_y", pa.list_(pa.float32())),
        ("player_teammate", pa.list_(pa.bool_())),
        ("player_actor", pa.list_(pa.bool_())),
        ("player_keeper", pa.list_(pa.bool_())),
    ]
)

#: Columns holding one list per decision. All must have equal length within a
#: row; `row_for_state` guarantees it by construction and a test enforces it.
LIST_COLUMNS: tuple[str, ...] = (
    "player_x",
    "player_y",
    "player_teammate",
    "player_actor",
    "player_keeper",
)


class MissingPlayerSetsError(RuntimeError):
    """The player-set table has not been built."""


@dataclass
class PlayerSetReport:
    """What a build actually wrote. Counted, never estimated."""

    decisions_by_split: dict[str, int] = field(default_factory=dict)
    matches_by_split: dict[str, int] = field(default_factory=dict)
    players_by_split: dict[str, int] = field(default_factory=dict)
    decisions_without_frame: int = 0
    skipped_corrupt: list[str] = field(default_factory=list)

    @property
    def total_decisions(self) -> int:
        return sum(self.decisions_by_split.values())

    def mean_players(self, split: str) -> float:
        n = self.decisions_by_split.get(split, 0)
        return self.players_by_split.get(split, 0) / n if n else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "decisions_by_split": self.decisions_by_split,
            "matches_by_split": self.matches_by_split,
            "total_decisions": self.total_decisions,
            "mean_players_per_decision": {
                s: round(self.mean_players(s), 2) for s in self.decisions_by_split
            },
            "decisions_without_frame": self.decisions_without_frame,
            "skipped_corrupt": self.skipped_corrupt,
        }


def row_for_state(state: Any) -> dict[str, Any]:
    """Flatten a :class:`DecisionState`'s player set into one Parquet row.

    The five list columns are built in a single pass over the same tuple, so
    they are necessarily parallel and equal in length.
    """
    xs: list[float] = []
    ys: list[float] = []
    teammate: list[bool] = []
    actor: list[bool] = []
    keeper: list[bool] = []
    for p in state.players:
        xs.append(float(p.location[0]))
        ys.append(float(p.location[1]))
        teammate.append(bool(p.teammate))
        actor.append(bool(p.actor))
        keeper.append(bool(p.keeper))
    return {
        "match_id": state.match_id,
        "event_id": state.event_id,
        "origin_x": float(state.origin[0]),
        "origin_y": float(state.origin[1]),
        "n_players": len(xs),
        "player_x": xs,
        "player_y": ys,
        "player_teammate": teammate,
        "player_actor": actor,
        "player_keeper": keeper,
    }


def build_player_set_table(
    *,
    output_dir: Path | None = None,
    match_limit: int | None = None,
    include_splits: frozenset[Split] | None = None,
    batch_rows: int = PLAYER_SET_BATCH_ROWS,
    progress: Any = None,
) -> PlayerSetReport:
    """Write the per-decision player-set table as partitioned Parquet.

    Iterates the same ``iter_on_ball_actions`` stream as the candidate build, so
    the two tables cover exactly the same decisions and join one-to-one.

    Args:
        output_dir: Destination. Defaults to ``data/processed/player_sets``.
        match_limit: Process at most this many matches per split (smoke test).
        include_splits: Restrict to these splits. Defaults to all but EXCLUDED.
        batch_rows: Rows buffered before each Parquet flush.
        progress: Optional callable taking a status string.
    """
    say = progress or (lambda _m: None)
    out = output_dir or (paths.processed / "player_sets")
    wanted = include_splits or frozenset(s for s in Split if s is not Split.EXCLUDED)
    report = PlayerSetReport()

    inventory = sb.load_match_inventory()
    grouped = split_mod.partition(inventory)
    writers: dict[Split, _SplitWriter] = {}

    try:
        for split in sorted(wanted, key=lambda s: s.value):
            matches = grouped.get(split, [])
            if match_limit is not None:
                matches = matches[:match_limit]
            if not matches:
                continue

            writer = writers.setdefault(
                split, _SplitWriter(out / f"split={split.value}", batch_rows, SCHEMA)
            )
            say(f"{split.value}: {len(matches)} matches")

            decisions = 0
            players = 0
            seen_ids: set[str] = set()
            for match, events, frames in sb.iter_matches(matches):
                seen_ids.add(match.match_id)
                for event, frame in sb.iter_on_ball_actions(events, frames):
                    state = state_from_event(event, frame, match.match_id)
                    if not state.has_frame:
                        report.decisions_without_frame += 1
                    row = row_for_state(state)
                    writer.add(row)
                    decisions += 1
                    players += row["n_players"]
                if len(seen_ids) % 25 == 0:
                    say(f"  {split.value}: {len(seen_ids)}/{len(matches)} matches")

            report.skipped_corrupt.extend(
                m.match_id for m in matches if m.match_id not in seen_ids
            )
            report.matches_by_split[split.value] = len(seen_ids)
            report.decisions_by_split[split.value] = decisions
            report.players_by_split[split.value] = players
            writer.close()
            say(
                f"  {split.value}: {decisions:,} decisions, "
                f"{report.mean_players(split.value):.2f} players each"
            )
    finally:
        for writer in writers.values():
            writer.close()

    return report


def load_player_sets(split: Split, dataset_dir: Path | None = None) -> Any:
    """Load one split's player-set table as a pandas DataFrame.

    Decisions are keyed by ``(match_id, event_id)``; list columns come back as
    numpy object arrays of per-decision arrays.
    """
    root = dataset_dir or (paths.processed / "player_sets")
    if not root.exists():
        raise MissingPlayerSetsError(
            f"{root} not found. Run: uv run python scripts/build_player_sets.py"
        )
    dataset = ds.dataset(root, format="parquet", partitioning="hive")
    table = dataset.filter(ds.field("split") == split.value).to_table(
        columns=list(SCHEMA.names)
    )
    if table.num_rows == 0:
        raise MissingPlayerSetsError(
            f"{root} holds no rows for split={split.value}. Was it built with "
            "--limit, or with --splits excluding it?"
        )
    return table.to_pandas()
