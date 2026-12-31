"""Baseline models for the pass-success component.

These are the models the neural architecture must beat (MODEL_RESEARCH.md §10.2).
Three rungs, in increasing order of capability:

1. **Base rate** -- predict the training completion rate for every pass. The
   floor. Any model that fails to beat this is useless.
2. **Logistic regression** -- a linear, fully interpretable reference.
3. **Gradient boosting** -- the honest competitor. Grinsztajn et al. (NeurIPS
   2022) find tree ensembles still lead on tabular data of this shape, so this
   is the number a set encoder has to improve on.

Only rows for the **observed** candidate are used: those are the actions that
actually happened and therefore the only ones with a label. The unplayed
candidates are what the eventual counterfactual model will score, and the gap
between the two populations is the covariate-shift problem recorded in
MODEL_RESEARCH.md §15.2.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.dataset as ds

from beyond_the_result.config import paths, settings
from beyond_the_result.data import labels as label_mod
from beyond_the_result.data import splits as split_mod
from beyond_the_result.data import statsbomb as sb
from beyond_the_result.data.splits import Split
from beyond_the_result.evaluation.metrics import ProbabilisticReport, evaluate_probabilistic
from beyond_the_result.features.action_menu import ActionType
from beyond_the_result.features.extraction import FEATURE_COLUMNS


class MissingDatasetError(RuntimeError):
    """The processed candidate dataset has not been built."""


def load_outcome_table(matches: list[sb.MatchRef]) -> pd.DataFrame:
    """Outcome labels for every on-ball action in the given matches.

    Streams one match at a time. Returns columns
    ``match_id, event_id, action_type, success, is_goal, statsbomb_xg``.
    """
    rows: list[dict[str, Any]] = []
    for match, events, _frames in sb.iter_matches(matches, with_frames=False):
        rows.extend(o.as_dict() for o in label_mod.iter_outcomes(events, match.match_id))
    return pd.DataFrame(rows)


def load_observed_candidates(split: Split, dataset_dir: Path | None = None) -> pd.DataFrame:
    """Feature rows for the candidate that was actually played, for one split."""
    root = dataset_dir or (paths.processed / "candidates")
    if not root.exists():
        raise MissingDatasetError(
            f"{root} not found. Run: uv run python scripts/build_dataset.py"
        )
    dataset = ds.dataset(root, format="parquet", partitioning="hive")
    table = dataset.filter(
        (ds.field("split") == split.value) & (ds.field("observed"))
    ).to_table(columns=["match_id", "event_id", *FEATURE_COLUMNS])
    return table.to_pandas()


#: Extra outcome columns worth carrying for particular action types. Shots bring
#: StatsBomb's own xG as a *reference* value -- never a feature, only something
#: our xG model can be compared against.
EXTRA_OUTCOME_COLUMNS: dict[str, tuple[str, ...]] = {
    ActionType.SHOOT.value: ("is_goal", "statsbomb_xg"),
}


def build_success_table(
    split: Split,
    action_type: ActionType,
    dataset_dir: Path | None = None,
) -> pd.DataFrame:
    """Join observed candidates of one action type to their outcome labels.

    The label (``success``) comes from a separate table keyed by
    ``(match_id, event_id)``; it is never present in the feature file.

    ``ActionType.RETAIN`` returns empty by construction and that is not a bug:
    no StatsBomb event means "keep the ball where it is", so retain is a
    purely counterfactual option with no played instances to learn from. See
    ``models/success.py`` for how its probability is supplied instead.
    """
    features = load_observed_candidates(split, dataset_dir)
    features = features[features[f"action_type_{action_type.value}"]].copy()
    if features.empty:
        return features

    inventory = [
        m for m in sb.load_match_inventory() if split_mod.split_for(m) is split
    ]
    outcomes = load_outcome_table(inventory)
    outcomes = outcomes[outcomes["action_type"] == action_type.value]

    columns = ["match_id", "event_id", "success"]
    columns.extend(EXTRA_OUTCOME_COLUMNS.get(action_type.value, ()))
    merged = features.merge(
        outcomes[columns],
        on=["match_id", "event_id"],
        how="inner",
        validate="one_to_one",
    )
    return merged.dropna(subset=["success"])


def build_pass_success_table(split: Split, dataset_dir: Path | None = None) -> pd.DataFrame:
    """Observed pass candidates joined to their completion labels.

    Thin wrapper over :func:`build_success_table`, kept because the set-model
    pipeline and the Phase 2 baselines both address passes by name.
    """
    return build_success_table(split, ActionType.PASS, dataset_dir)


@dataclass
class BaselineResult:
    """One fitted baseline and how it scored on each evaluation split."""

    name: str
    reports: dict[str, ProbabilisticReport] = field(default_factory=dict)
    n_train: int = 0
    train_base_rate: float = 0.0
    feature_importance: dict[str, float] = field(default_factory=dict)
    #: Per-row probabilities per evaluation split, in row order. Needed for the
    #: paired match-level comparison in `evaluation.metrics.compare_models`;
    #: deliberately excluded from `as_dict`, which is written to JSON.
    predictions: dict[str, np.ndarray] = field(default_factory=dict, repr=False)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n_train": self.n_train,
            "train_base_rate": round(self.train_base_rate, 6),
            "reports": {k: v.as_dict() for k, v in self.reports.items()},
            "feature_importance": {
                k: round(v, 6)
                for k, v in sorted(
                    self.feature_importance.items(), key=lambda kv: -kv[1]
                )[:15]
            },
        }


def _xy(frame: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    x = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    y = frame["success"].to_numpy(dtype=int)
    return x, y


def train_pass_success_baselines(
    train: pd.DataFrame,
    evaluation_sets: dict[str, pd.DataFrame],
) -> list[BaselineResult]:
    """Fit and evaluate the three baseline rungs.

    All three see exactly the same features and the same splits, so the
    comparison between them is a comparison of model families and nothing else.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    x_train, y_train = _xy(train)
    base_rate = float(y_train.mean())
    results: list[BaselineResult] = []

    # --- 1. base rate ------------------------------------------------------ #
    base = BaselineResult("base_rate", n_train=len(y_train), train_base_rate=base_rate)
    for name, frame in evaluation_sets.items():
        _, y = _xy(frame)
        probabilities = np.full(y.shape, base_rate)
        base.predictions[name] = probabilities
        base.reports[name] = evaluate_probabilistic(
            f"base_rate/{name}",
            y,
            probabilities,
            baseline_rate=base_rate,
        )
    results.append(base)

    # --- 2. logistic regression -------------------------------------------- #
    # Scaler fitted inside the pipeline on the training split only, so no
    # distributional information leaks from the evaluation splits.
    logistic = make_pipeline(
        StandardScaler(),
        LogisticRegression(max_iter=1000, random_state=settings.random_seed),
    )
    logistic.fit(x_train, y_train)
    lr = BaselineResult("logistic_regression", n_train=len(y_train), train_base_rate=base_rate)
    coefs = logistic.named_steps["logisticregression"].coef_[0]
    lr.feature_importance = {
        name: float(abs(c)) for name, c in zip(FEATURE_COLUMNS, coefs, strict=True)
    }
    for name, frame in evaluation_sets.items():
        x, y = _xy(frame)
        probabilities = logistic.predict_proba(x)[:, 1]
        lr.predictions[name] = probabilities
        lr.reports[name] = evaluate_probabilistic(
            f"logistic/{name}",
            y,
            probabilities,
            baseline_rate=base_rate,
        )
    results.append(lr)

    # --- 3. gradient boosting ---------------------------------------------- #
    gbm = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.1,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=settings.random_seed,
    )
    gbm.fit(x_train, y_train)
    gb = BaselineResult("gradient_boosting", n_train=len(y_train), train_base_rate=base_rate)
    for name, frame in evaluation_sets.items():
        x, y = _xy(frame)
        probabilities = gbm.predict_proba(x)[:, 1]
        gb.predictions[name] = probabilities
        gb.reports[name] = evaluate_probabilistic(
            f"gbm/{name}",
            y,
            probabilities,
            baseline_rate=base_rate,
        )
    results.append(gb)

    return results
