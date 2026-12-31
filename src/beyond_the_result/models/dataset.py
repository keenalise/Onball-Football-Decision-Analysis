"""Assemble model-ready tensors for the pass-success component.

Joins three tables that are deliberately kept apart on disk:

======================== ===================================================
``candidates``           29 flat features per (decision, candidate)
``player_sets``          the freeze-frame players, per decision
outcome labels           recomputed from events, never stored beside features
======================== ===================================================

The join key is ``(match_id, event_id)``, and because only the *observed* pass
candidate is used there is exactly one row per decision, which
``validate="one_to_one"`` enforces rather than assumes.

**Why framed decisions only (by default).** 12.8% of decisions have no 360
freeze frame `[MEASURED]`. A set encoder given an empty set has nothing to
encode and falls back on the context vector -- as does the GBM, whose
freeze-frame features are sentinels there. Including those rows adds a
population where every model behaves identically, diluting the contrast that
experiment E2 exists to measure. So ``require_frame`` defaults to True, and the
GBM is re-scored on the identical subset so the comparison is like-for-like.
Set it False to measure the full population instead; the row counts are
reported either way.

**Scaling is fitted on training data only.** Token dimensions are already O(1)
by construction, but context features are not (``minute`` runs to 90+). A scaler
fitted on an evaluation split would leak its distribution, so
:class:`ContextScaler` is fitted once on train and applied everywhere.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from beyond_the_result.config import paths
from beyond_the_result.data.player_sets import LIST_COLUMNS, MissingPlayerSetsError
from beyond_the_result.data.player_sets import SCHEMA as PLAYER_SET_SCHEMA
from beyond_the_result.data.splits import Split
from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models import tokens as tok
from beyond_the_result.models.baselines import build_pass_success_table

#: Width every padded batch is built to. Frames never exceed 22 players, so this
#: is a bound rather than a sampling policy; `pad_player_arrays` raises if a
#: decision ever exceeds it rather than truncating silently.
MAX_PLAYERS: int = 22


@dataclass
class ContextScaler:
    """Standardises the context vector. Fit on training data, only ever once."""

    mean: np.ndarray
    std: np.ndarray

    @classmethod
    def fit(cls, context: np.ndarray) -> ContextScaler:
        mean = context.mean(axis=0)
        std = context.std(axis=0)
        # A constant column carries no information; dividing by its zero spread
        # would produce NaN, so leave it at zero variance and let it centre out.
        std = np.where(std < 1e-8, 1.0, std)
        return cls(mean=mean.astype(np.float32), std=std.astype(np.float32))

    def transform(self, context: np.ndarray) -> np.ndarray:
        return ((context - self.mean) / self.std).astype(np.float32)

    def as_dict(self) -> dict[str, Any]:
        return {"mean": self.mean.tolist(), "std": self.std.tolist()}


@dataclass
class TensorBundle:
    """Everything one split contributes to training or evaluation.

    ``match_id`` is retained so bootstrap intervals can resample **matches**
    rather than actions -- actions within a match are not independent
    (AGENTS.md §2.6).
    """

    tokens: np.ndarray  # (n, MAX_PLAYERS, TOKEN_DIM)
    mask: np.ndarray  # (n, MAX_PLAYERS)
    context: np.ndarray  # (n, CONTEXT_DIM)
    labels: np.ndarray  # (n,)
    match_id: np.ndarray  # (n,)
    aggregates: np.ndarray  # (n, 4) the features withheld from the set models
    n_rows_before_frame_filter: int = 0

    def __len__(self) -> int:
        return len(self.labels)

    @property
    def base_rate(self) -> float:
        return float(self.labels.mean()) if len(self.labels) else 0.0

    @property
    def mean_players(self) -> float:
        return float(self.mask.sum(axis=1).mean()) if len(self.mask) else 0.0

    def summary(self) -> dict[str, Any]:
        return {
            "rows": len(self),
            "rows_before_frame_filter": self.n_rows_before_frame_filter,
            "base_rate": round(self.base_rate, 6),
            "mean_visible_players": round(self.mean_players, 3),
            "rows_with_empty_set": int((~self.mask.any(axis=1)).sum()),
        }

    def scaled_context(self, scaler: ContextScaler) -> np.ndarray:
        return scaler.transform(self.context)

    @property
    def visible_opponents(self) -> np.ndarray:
        """Per-row visible-opponent count, read from the *unscaled* context.

        Experiment E5 stratifies on this. The context block is stored unscaled --
        scaling happens at predict time -- so the raw count is available here
        without having to invert the scaler.
        """
        return self.context[:, tok.CONTEXT_COLUMNS.index("n_visible_opponents")]

    def baseline_frame(self) -> pd.DataFrame:
        """The same rows as a flat table with all 29 GBM features plus the label.

        Reassembled **by name** from the context and aggregate blocks, which
        together partition ``FEATURE_COLUMNS``. This is what lets the GBM be
        re-scored on provably the same rows as the set models: the comparison in
        MODEL_RESEARCH.md §12.2 E2 is otherwise between two different
        populations, since the set models drop frameless decisions.
        """
        data = {
            name: self.context[:, i] for i, name in enumerate(tok.CONTEXT_COLUMNS)
        }
        data.update(
            {name: self.aggregates[:, i] for i, name in enumerate(tok.AGGREGATE_COLUMNS)}
        )
        frame = pd.DataFrame(data)[list(FEATURE_COLUMNS)]
        frame["success"] = self.labels
        frame["match_id"] = self.match_id
        return frame


def _load_player_set_arrays(
    split: Split, keys: pd.DataFrame, dataset_dir: Path | None = None
) -> tuple[dict[str, np.ndarray], np.ndarray]:
    """Flat player attributes and row offsets, ordered to match ``keys``.

    ``keys`` must hold ``match_id`` and ``event_id`` in the order the tensors
    will use. Reordering happens here, once, rather than row-by-row later.
    """
    root = dataset_dir or (paths.processed / "player_sets")
    if not root.exists():
        raise MissingPlayerSetsError(
            f"{root} not found. Run: uv run python scripts/build_player_sets.py"
        )
    dataset = ds.dataset(root, format="parquet", partitioning="hive")
    table = dataset.filter(ds.field("split") == split.value).to_table(
        columns=list(PLAYER_SET_SCHEMA.names)
    )
    if table.num_rows == 0:
        raise MissingPlayerSetsError(
            f"{root} holds no rows for split={split.value}. Was it built with --limit?"
        )

    index = pd.DataFrame(
        {
            "match_id": table.column("match_id").to_pandas(),
            "event_id": table.column("event_id").to_pandas(),
            "row": np.arange(table.num_rows),
        }
    )
    wanted = keys.merge(index, on=["match_id", "event_id"], how="left", validate="one_to_one")
    missing = int(wanted["row"].isna().sum())
    if missing:
        raise MissingPlayerSetsError(
            f"{missing} of {len(keys)} decisions in split={split.value} have no "
            "player-set row. The two tables were built from different corpora; "
            "rebuild both with scripts/build_dataset.py and "
            "scripts/build_player_sets.py."
        )

    taken = table.take(wanted["row"].to_numpy().astype(np.int64))
    values: dict[str, np.ndarray] = {}
    offsets: np.ndarray | None = None
    for name in LIST_COLUMNS:
        column = taken.column(name).combine_chunks()
        values[name] = np.asarray(column.values)
        current = np.asarray(column.offsets, dtype=np.int64)
        if offsets is None:
            offsets = current
        elif not np.array_equal(offsets, current):
            raise MissingPlayerSetsError(
                f"list column {name!r} has offsets disagreeing with the others; "
                "the player-set table is malformed"
            )
    assert offsets is not None
    return values, offsets


def build_pass_success_tensors(
    split: Split,
    *,
    require_frame: bool = True,
    token_config: tok.TokenConfig | None = None,
    candidate_dir: Path | None = None,
    player_set_dir: Path | None = None,
) -> TensorBundle:
    """Assemble one split into model-ready arrays.

    Args:
        split: Which split to build.
        require_frame: Keep only decisions with at least one visible player.
        token_config: Tokenisation options; an ablation axis.
        candidate_dir: Override the candidate dataset location.
        player_set_dir: Override the player-set table location.
    """
    frame = build_pass_success_table(split, candidate_dir)
    if frame.empty:
        raise ValueError(f"no observed passes with labels in split={split.value}")
    before = len(frame)

    if require_frame:
        frame = frame[frame["has_frame"]].reset_index(drop=True)
        if frame.empty:
            raise ValueError(f"no framed observed passes in split={split.value}")
    else:
        frame = frame.reset_index(drop=True)

    keys = frame[["match_id", "event_id"]]
    values, offsets = _load_player_set_arrays(split, keys, player_set_dir)
    padded, mask = tok.pad_player_arrays(
        values=values, offsets=offsets, max_players=MAX_PLAYERS
    )

    token_array, token_mask = tok.tokenise_batch(
        **padded,
        mask=mask,
        origin=frame[["origin_x", "origin_y"]].to_numpy(dtype=np.float64),
        target=frame[["target_x", "target_y"]].to_numpy(dtype=np.float64),
        config=token_config,
    )

    return TensorBundle(
        tokens=token_array,
        mask=token_mask,
        context=frame[list(tok.CONTEXT_COLUMNS)].to_numpy(dtype=np.float32),
        labels=frame["success"].to_numpy(dtype=np.float32),
        match_id=frame["match_id"].to_numpy(),
        aggregates=frame[list(tok.AGGREGATE_COLUMNS)].to_numpy(dtype=np.float32),
        n_rows_before_frame_filter=before,
    )


@dataclass
class SplitBundles:
    """All four splits, assembled once and reused across architectures."""

    train: TensorBundle
    evaluation: dict[str, TensorBundle] = field(default_factory=dict)
    scaler: ContextScaler | None = None

    def summary(self) -> dict[str, Any]:
        out = {"train": self.train.summary()}
        out.update({name: b.summary() for name, b in self.evaluation.items()})
        return out


#: Evaluation splits and the names used for them in every report.
EVALUATION_SPLITS: tuple[tuple[str, Split], ...] = (
    ("validation", Split.VALIDATION),
    ("test_in_domain", Split.TEST_IN_DOMAIN),
    ("test_cross_domain", Split.TEST_CROSS_DOMAIN),
)


def load_all_splits(
    *,
    require_frame: bool = True,
    token_config: tok.TokenConfig | None = None,
    candidate_dir: Path | None = None,
    player_set_dir: Path | None = None,
    progress: Any = None,
) -> SplitBundles:
    """Assemble every split and fit the context scaler on training data alone."""
    say = progress or (lambda _m: None)

    say("assembling train")
    train = build_pass_success_tensors(
        Split.TRAIN,
        require_frame=require_frame,
        token_config=token_config,
        candidate_dir=candidate_dir,
        player_set_dir=player_set_dir,
    )
    scaler = ContextScaler.fit(train.context)

    evaluation: dict[str, TensorBundle] = {}
    for name, split in EVALUATION_SPLITS:
        say(f"assembling {name}")
        evaluation[name] = build_pass_success_tensors(
            split,
            require_frame=require_frame,
            token_config=token_config,
            candidate_dir=candidate_dir,
            player_set_dir=player_set_dir,
        )

    return SplitBundles(train=train, evaluation=evaluation, scaler=scaler)
