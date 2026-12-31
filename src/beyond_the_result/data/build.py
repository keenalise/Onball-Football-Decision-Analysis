"""Materialise the candidate-level dataset to Parquet.

Streams the corpus one match at a time and writes one row per
``(decision, candidate)`` pair, partitioned by split. Memory stays flat: a batch
is flushed and released rather than accumulated, so the ~7-10M row output never
has to fit in RAM.

Output layout::

    data/processed/candidates/
        split=train/part-0000.parquet
        split=validation/part-0000.parquet
        ...

Partitioning by split rather than by competition is deliberate: it makes it
physically awkward to train on an evaluation partition by accident.
"""

from __future__ import annotations

import logging
from collections.abc import Iterator
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq

from beyond_the_result.config import paths
from beyond_the_result.data import splits as split_mod
from beyond_the_result.data import statsbomb as sb
from beyond_the_result.data.splits import Split
from beyond_the_result.features.action_menu import MenuConfig, build_menu, state_from_event
from beyond_the_result.features.extraction import extract_menu

logger = logging.getLogger(__name__)

#: Rows per Parquet row group. 100k keeps each flush well under a gigabyte.
DEFAULT_BATCH_ROWS = 100_000

#: Explicit schema. Writing it by hand rather than inferring means a change to
#: the feature set is a deliberate edit here, not a silent shift in dtypes
#: between one build and the next.
SCHEMA = pa.schema(
    [
        ("match_id", pa.string()),
        ("event_id", pa.string()),
        ("candidate_index", pa.int16()),
        ("action_type_pass", pa.bool_()),
        ("action_type_shoot", pa.bool_()),
        ("action_type_carry", pa.bool_()),
        ("action_type_retain", pa.bool_()),
        ("is_teammate_target", pa.bool_()),
        ("origin_x", pa.float32()),
        ("origin_y", pa.float32()),
        ("origin_distance_to_goal", pa.float32()),
        ("origin_angle_to_goal", pa.float32()),
        ("target_x", pa.float32()),
        ("target_y", pa.float32()),
        ("target_distance_to_goal", pa.float32()),
        ("target_angle_to_goal", pa.float32()),
        ("action_length", pa.float32()),
        ("action_bearing_rel_goal", pa.float32()),
        ("progression", pa.float32()),
        ("is_forward", pa.bool_()),
        ("opponents_in_lane", pa.int8()),
        ("nearest_opponent_at_origin", pa.float32()),
        ("nearest_opponent_at_target", pa.float32()),
        ("opponents_closer_to_goal_than_target", pa.int8()),
        ("has_frame", pa.bool_()),
        ("n_visible_opponents", pa.int8()),
        ("n_visible_teammates", pa.int8()),
        ("target_visible", pa.bool_()),
        ("under_pressure", pa.bool_()),
        ("period", pa.int8()),
        ("minute", pa.int16()),
        ("play_pattern_code", pa.int8()),
        ("observed", pa.bool_()),
    ]
)


@dataclass
class BuildReport:
    """What a build actually produced. Every number is counted, not estimated."""

    rows_by_split: dict[str, int] = field(default_factory=dict)
    decisions_by_split: dict[str, int] = field(default_factory=dict)
    matches_by_split: dict[str, int] = field(default_factory=dict)
    skipped_corrupt: list[str] = field(default_factory=list)
    decisions_without_frame: int = 0
    decisions_without_observed_match: int = 0

    @property
    def total_rows(self) -> int:
        return sum(self.rows_by_split.values())

    @property
    def total_decisions(self) -> int:
        return sum(self.decisions_by_split.values())

    @property
    def mean_candidates(self) -> float:
        return self.total_rows / self.total_decisions if self.total_decisions else 0.0

    def merge(self, other: BuildReport) -> None:
        """Add the counts of a build that covered other splits."""
        self.rows_by_split.update(other.rows_by_split)
        self.decisions_by_split.update(other.decisions_by_split)
        self.matches_by_split.update(other.matches_by_split)
        self.skipped_corrupt.extend(other.skipped_corrupt)
        self.decisions_without_frame += other.decisions_without_frame
        self.decisions_without_observed_match += other.decisions_without_observed_match

    def as_dict(self) -> dict[str, Any]:
        return {
            "rows_by_split": self.rows_by_split,
            "decisions_by_split": self.decisions_by_split,
            "matches_by_split": self.matches_by_split,
            "total_rows": self.total_rows,
            "total_decisions": self.total_decisions,
            "mean_candidates_per_decision": round(self.mean_candidates, 2),
            "decisions_without_frame": self.decisions_without_frame,
            "decisions_without_observed_match": self.decisions_without_observed_match,
            "skipped_corrupt": self.skipped_corrupt,
        }


def _rows_for_match(
    match: sb.MatchRef,
    events: list[dict[str, Any]],
    frames: dict[str, dict[str, Any]],
    cfg: MenuConfig,
    report: BuildReport,
) -> Iterator[tuple[dict[str, Any], int]]:
    """Yield ``(row, is_first_row_of_a_new_decision)`` for one match.

    The flag lets the caller count decisions in the same pass as the rows,
    avoiding a second traversal of the events.
    """
    for event, frame in sb.iter_on_ball_actions(events, frames):
        state = state_from_event(event, frame, match.match_id)
        if not state.has_frame:
            report.decisions_without_frame += 1
        menu = build_menu(state, cfg)
        if not any(c.observed for c in menu):
            report.decisions_without_observed_match += 1
        for i, row in enumerate(extract_menu(state, menu, cfg)):
            yield row, 1 if i == 0 else 0


def match_candidates(
    match: sb.MatchRef,
    events: list[dict[str, Any]],
    frames: dict[str, dict[str, Any]],
    cfg: MenuConfig | None = None,
) -> pd.DataFrame:
    """One match's candidate rows in memory, identical to the built dataset.

    Goes through the same row generator and :data:`SCHEMA` as the Parquet build:
    the float32 rounding is part of what the models were fitted on.
    """
    rows = [
        row for row, _new in _rows_for_match(match, events, frames, cfg or MenuConfig(), BuildReport())
    ]
    columns = {name: [r[name] for r in rows] for name in SCHEMA.names}
    return pa.Table.from_pydict(columns, schema=SCHEMA).to_pandas()


class _SplitWriter:
    """Buffered Parquet writer for one split.

    Generic over the schema so the candidate table and the player-set table
    (``data/player_sets.py``) share one implementation; the column order comes
    from the schema itself, so the two cannot drift apart.
    """

    def __init__(self, directory: Path, batch_rows: int, schema: pa.Schema = SCHEMA) -> None:
        self.directory = directory
        self.batch_rows = batch_rows
        self.schema = schema
        self.directory.mkdir(parents=True, exist_ok=True)
        self._writer: pq.ParquetWriter | None = None
        self._buffer: list[dict[str, Any]] = []
        self.rows_written = 0

    def add(self, row: dict[str, Any]) -> None:
        self._buffer.append(row)
        if len(self._buffer) >= self.batch_rows:
            self.flush()

    def flush(self) -> None:
        if not self._buffer:
            return
        columns = {name: [r[name] for r in self._buffer] for name in self.schema.names}
        table = pa.Table.from_pydict(columns, schema=self.schema)
        if self._writer is None:
            self._writer = pq.ParquetWriter(
                self.directory / "part-0000.parquet", self.schema, compression="zstd"
            )
        self._writer.write_table(table)
        self.rows_written += len(self._buffer)
        self._buffer.clear()

    def close(self) -> None:
        self.flush()
        if self._writer is not None:
            self._writer.close()
            self._writer = None


def build_candidate_dataset(
    *,
    output_dir: Path | None = None,
    menu_config: MenuConfig | None = None,
    match_limit: int | None = None,
    include_splits: frozenset[Split] | None = None,
    batch_rows: int = DEFAULT_BATCH_ROWS,
    progress: Any = None,
) -> BuildReport:
    """Build the candidate dataset and write it as partitioned Parquet.

    Args:
        output_dir: Destination. Defaults to ``data/processed/candidates``.
        menu_config: Action-menu parameters; the main ablation axis.
        match_limit: Process at most this many matches per split. Use a small
            value for a smoke test before committing to a full build.
        include_splits: Restrict to these splits. Defaults to everything except
            :attr:`Split.EXCLUDED`.
        batch_rows: Rows buffered before each Parquet flush.
        progress: Optional callable taking a status string.

    Returns:
        A :class:`BuildReport` of what was actually written.
    """
    say = progress or (lambda _m: None)
    cfg = menu_config or MenuConfig()
    out = output_dir or (paths.processed / "candidates")
    wanted = include_splits or frozenset(s for s in Split if s is not Split.EXCLUDED)
    report = BuildReport()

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
                split, _SplitWriter(out / f"split={split.value}", batch_rows)
            )
            say(f"{split.value}: {len(matches)} matches")

            decisions = 0
            seen_ids: set[str] = set()
            for match, events, frames in sb.iter_matches(matches):
                seen_ids.add(match.match_id)
                for row, is_new_decision in _rows_for_match(match, events, frames, cfg, report):
                    writer.add(row)
                    decisions += is_new_decision
                if len(seen_ids) % 25 == 0:
                    say(f"  {split.value}: {len(seen_ids)}/{len(matches)} matches")

            # iter_matches silently skips matches whose 360 file is corrupt
            # upstream; recover which ones so the report is honest.
            report.skipped_corrupt.extend(m.match_id for m in matches if m.match_id not in seen_ids)
            report.matches_by_split[split.value] = len(seen_ids)
            report.decisions_by_split[split.value] = decisions
            writer.close()
            report.rows_by_split[split.value] = writer.rows_written
            say(f"  {split.value}: {writer.rows_written:,} rows from {decisions:,} decisions")
    finally:
        for writer in writers.values():
            writer.close()

    return report
