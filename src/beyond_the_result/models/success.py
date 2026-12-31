"""P(success | s, a) for every action type in the menu.

``Q(s,a) = P(succ) * V(s_succ) + (1 - P(succ)) * V(s_fail)`` needs a success
probability for **every** candidate, not just passes. The four types mean
different things and have very different amounts of evidence `[MEASURED]`:

============ ============== ==========================================
Action type  Train examples What "success" means
============ ============== ==========================================
pass         229,639        the ball reached a teammate
carry        192,789        the team still had the ball afterwards
shoot        5,129          the ball went in
retain       **0**          keep the ball where it is
============ ============== ==========================================

**Three consequences follow from that table, and each is a modelling decision
rather than an implementation detail.**

1. **No deep xG.** 5,129 shots carrying roughly 1,292 goals supports a
   gradient-boosted tree and nothing larger (CONTEXT.md §12, §11.6). The xG head
   is therefore a GBM, and it is compared against StatsBomb's own xG as an
   external reference.

2. **Retain has no played instances at all.** No StatsBomb event type means "keep
   the ball where it is", so retain is a purely counterfactual option: the menu
   generates it for every decision and the data can never label it. Its
   probability is supplied by :class:`RetainPolicy`, which is an *assumption*,
   declared and ablatable, not an estimate. Letting it default silently to a
   pass model's output would be the quiet kind of wrong.

3. **Every candidate is scored out of distribution.** These models are fitted on
   actions players *chose* and applied to the ones they did not (CONTEXT.md §12,
   the main internal-validity threat). ``out_of_support_fraction`` measures how
   far that reaches rather than leaving it as a caveat in prose.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np
import pandas as pd

from beyond_the_result.config import settings
from beyond_the_result.data.splits import Split
from beyond_the_result.evaluation.metrics import (
    ProbabilisticReport,
    calibration_in_the_large,
    evaluate_probabilistic,
)
from beyond_the_result.features.action_menu import ActionType
from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models.baselines import build_success_table

#: Action types that can be fitted from played actions. Retain cannot.
LEARNABLE_TYPES: tuple[ActionType, ...] = (
    ActionType.PASS,
    ActionType.CARRY,
    ActionType.SHOOT,
)

#: Below this many training rows, a gradient-boosted model is not fitted and the
#: base rate is used instead -- with the substitution recorded, not hidden.
MIN_ROWS_FOR_GBM: int = 500


class InsufficientDataError(RuntimeError):
    """Too few labelled examples to fit anything, even a base rate."""


@dataclass(frozen=True)
class RetainPolicy:
    """How the unlearnable ``retain`` option is assigned a success probability.

    Retain means "keep possession without advancing it". There is no played
    action to learn from, so a value has to be *chosen*. Three honest options,
    and the reason the default is what it is:

    - ``"base_rate"`` (default) -- the empirical rate at which a team still has
      the ball at the next event. Measured from data, assumes nothing about
      geometry, and is the most defensible of the three.
    - ``"constant"`` -- a fixed probability, for sensitivity analysis.
    - ``"exclude"`` -- drop retain from the menu entirely. CONTEXT.md §13.4
      already lists "pass-only vs full menu" as an ablation axis, so this is the
      setting that answers it.

    Whichever is chosen, ``DecisionQuality`` records it in its report. A reader
    must be able to see that this number was assumed.
    """

    mode: str = "base_rate"
    constant: float = 0.85
    #: Penalty applied under pressure, in probability points. Keeping the ball
    #: while pressed is harder; 0.0 disables the adjustment.
    pressure_penalty: float = 0.10

    def __post_init__(self) -> None:
        if self.mode not in {"base_rate", "constant", "exclude"}:
            raise ValueError(
                f"unknown retain mode {self.mode!r}; "
                "choose base_rate, constant or exclude"
            )

    @property
    def excluded(self) -> bool:
        return self.mode == "exclude"

    def probability(
        self, base_rate: float, under_pressure: np.ndarray
    ) -> np.ndarray:
        """Success probability for retain candidates.

        Args:
            base_rate: Measured possession-retention rate, used in base_rate mode.
            under_pressure: Per-candidate pressure flag.
        """
        pressed = np.asarray(under_pressure, dtype=float)
        level = base_rate if self.mode == "base_rate" else self.constant
        return np.clip(level - self.pressure_penalty * pressed, 0.0, 1.0)

    def as_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "constant": self.constant,
            "pressure_penalty": self.pressure_penalty,
            "note": "retain has no played instances; this probability is assumed",
        }


class SuccessProvider(Protocol):
    """Anything that can score P(success) for a block of candidate rows."""

    def predict(self, frame: pd.DataFrame, action_type: ActionType) -> np.ndarray:
        """Success probabilities for rows all of one action type."""
        ...


@dataclass
class SuccessModel:
    """One fitted success model for one action type."""

    action_type: ActionType
    #: The fitted estimator, or None when the base rate is used instead.
    estimator: Any = None
    base_rate: float = 0.0
    n_train: int = 0
    reports: dict[str, ProbabilisticReport] = field(default_factory=dict)
    #: Only populated for shots: how our xG compares to StatsBomb's.
    reference_comparison: dict[str, Any] = field(default_factory=dict)
    feature_importance: dict[str, float] = field(default_factory=dict)

    @property
    def is_base_rate_only(self) -> bool:
        return self.estimator is None

    def predict(self, frame: pd.DataFrame) -> np.ndarray:
        """Success probabilities for a block of candidate rows."""
        if frame.empty:
            return np.zeros(0, dtype=np.float64)
        if self.estimator is None:
            return np.full(len(frame), self.base_rate, dtype=np.float64)
        x = frame[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
        return self.estimator.predict_proba(x)[:, 1].astype(np.float64)

    def as_dict(self) -> dict[str, Any]:
        return {
            "action_type": self.action_type.value,
            "n_train": self.n_train,
            "base_rate": round(self.base_rate, 6),
            "base_rate_only": self.is_base_rate_only,
            "reports": {k: v.as_dict() for k, v in self.reports.items()},
            "reference_comparison": self.reference_comparison,
            "feature_importance": {
                k: round(v, 6)
                for k, v in sorted(self.feature_importance.items(), key=lambda kv: -kv[1])[
                    :10
                ]
            },
        }


def train_success_model(
    action_type: ActionType,
    train: pd.DataFrame,
    evaluation_sets: dict[str, pd.DataFrame],
) -> SuccessModel:
    """Fit one action type's success model and score it on every split.

    Uses gradient boosting, which Grinsztajn et al. (NeurIPS 2022) find still
    leads on tabular data of this shape, and which is the only defensible family
    for the 5,129-shot xG head.
    """
    from sklearn.ensemble import HistGradientBoostingClassifier

    if train.empty:
        raise InsufficientDataError(
            f"no labelled training rows for {action_type.value}"
        )

    y = train["success"].to_numpy(dtype=int)
    base_rate = float(y.mean())
    model = SuccessModel(
        action_type=action_type, base_rate=base_rate, n_train=len(y)
    )

    if len(y) < MIN_ROWS_FOR_GBM or len(np.unique(y)) < 2:
        # Recorded rather than silently substituted: a reader must be able to
        # see that this head is a constant.
        for name, frame in evaluation_sets.items():
            if frame.empty:
                continue
            truth = frame["success"].to_numpy(dtype=int)
            model.reports[name] = evaluate_probabilistic(
                f"{action_type.value}/base_rate/{name}",
                truth,
                np.full(truth.shape, base_rate),
                baseline_rate=base_rate,
            )
        return model

    x = train[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    estimator = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.1,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=settings.random_seed,
    )
    estimator.fit(x, y)
    model.estimator = estimator

    for name, frame in evaluation_sets.items():
        if frame.empty:
            continue
        truth = frame["success"].to_numpy(dtype=int)
        model.reports[name] = evaluate_probabilistic(
            f"{action_type.value}/{name}",
            truth,
            model.predict(frame),
            baseline_rate=base_rate,
        )

    if action_type is ActionType.SHOOT:
        model.reference_comparison = compare_to_statsbomb_xg(model, evaluation_sets)
    return model


def _safe_correlation(a: np.ndarray, b: np.ndarray) -> float | None:
    """Pearson correlation, or None when either input has no variance.

    A base-rate head predicts a constant, and correlating a constant has no
    defined answer -- numpy returns NaN with a divide warning. None says "not
    computable" rather than smuggling a NaN into a JSON report.
    """
    if a.size < 2 or np.std(a) < 1e-12 or np.std(b) < 1e-12:
        return None
    return round(float(np.corrcoef(a, b)[0, 1]), 6)


def compare_to_statsbomb_xg(
    model: SuccessModel, evaluation_sets: dict[str, pd.DataFrame]
) -> dict[str, Any]:
    """Score our xG against StatsBomb's on the same shots.

    StatsBomb's xG is a *reference*, not a target: it is fitted on far more data
    than this corpus holds, so it is the thing to be beaten or matched, and
    losing to it is a reportable result rather than a bug. Both are scored by
    Brier and calibration-in-the-large on identical rows.
    """
    out: dict[str, Any] = {}
    for name, frame in evaluation_sets.items():
        if frame.empty or "statsbomb_xg" not in frame:
            continue
        usable = frame.dropna(subset=["statsbomb_xg"])
        if usable.empty:
            continue
        truth = usable["success"].to_numpy(dtype=int)
        ours = model.predict(usable)
        theirs = usable["statsbomb_xg"].to_numpy(dtype=float)
        our_report = evaluate_probabilistic(f"ours/{name}", truth, ours)
        their_report = evaluate_probabilistic(f"statsbomb/{name}", truth, theirs)
        out[name] = {
            "n": len(usable),
            "goal_rate": round(float(np.mean(truth)), 6),
            "ours_brier": round(our_report.brier, 6),
            "statsbomb_brier": round(their_report.brier, 6),
            "ours_log_loss": round(our_report.log_loss, 6),
            "statsbomb_log_loss": round(their_report.log_loss, 6),
            "ours_calibration_in_the_large": round(
                calibration_in_the_large(truth, ours), 6
            ),
            "statsbomb_calibration_in_the_large": round(
                calibration_in_the_large(truth, theirs), 6
            ),
            "correlation": _safe_correlation(ours, theirs),
        }
    return out


@dataclass
class SuccessSuite:
    """Success models for every action type, plus the retain assumption.

    This is what ``decision_quality.py`` consumes: one object that can score any
    candidate row regardless of its action type.
    """

    models: dict[str, SuccessModel] = field(default_factory=dict)
    retain: RetainPolicy = field(default_factory=RetainPolicy)
    #: Measured possession-retention rate, used by the retain policy.
    retention_base_rate: float = 0.0

    def predict(self, frame: pd.DataFrame, action_type: ActionType) -> np.ndarray:
        """Success probabilities for rows all of one action type."""
        if frame.empty:
            return np.zeros(0, dtype=np.float64)
        if action_type is ActionType.RETAIN:
            if self.retain.excluded:
                raise KeyError(
                    "retain is excluded by the active RetainPolicy, but retain "
                    "candidates reached the scorer; call "
                    "decision_quality.drop_excluded_candidates first"
                )
            return self.retain.probability(
                self.retention_base_rate, frame["under_pressure"].to_numpy()
            )
        model = self.models.get(action_type.value)
        if model is None:
            raise KeyError(
                f"no success model for {action_type.value}; "
                f"have {sorted(self.models)}"
            )
        return model.predict(frame)

    def as_dict(self) -> dict[str, Any]:
        return {
            "models": {k: v.as_dict() for k, v in self.models.items()},
            "retain_policy": self.retain.as_dict(),
            "retention_base_rate": round(self.retention_base_rate, 6),
        }


def measure_retention_base_rate(train: pd.DataFrame) -> float:
    """Empirical rate at which a team still has the ball after an on-ball action.

    Estimated from **carry** outcomes, because a carry's success label is exactly
    "the team still had the ball at the end" -- the closest observable analogue
    to retaining possession. This is the number ``RetainPolicy`` uses in
    ``base_rate`` mode, and it is measured rather than assumed.
    """
    if train.empty:
        raise InsufficientDataError("no carry rows from which to measure retention")
    return float(train["success"].to_numpy(dtype=int).mean())


def train_success_suite(
    *,
    retain: RetainPolicy | None = None,
    dataset_dir: Path | None = None,
    evaluation_splits: tuple[tuple[str, Split], ...] | None = None,
    progress: Any = None,
) -> SuccessSuite:
    """Fit success models for every learnable action type.

    Args:
        retain: How to handle the unlearnable retain option.
        dataset_dir: Override the candidate dataset location.
        evaluation_splits: ``(name, split)`` pairs to score on.
        progress: Optional callable taking a status string.
    """
    say = progress or (lambda _m: None)
    splits = evaluation_splits or (
        ("validation", Split.VALIDATION),
        ("test_in_domain", Split.TEST_IN_DOMAIN),
        ("test_cross_domain", Split.TEST_CROSS_DOMAIN),
    )
    suite = SuccessSuite(retain=retain or RetainPolicy())

    for action_type in LEARNABLE_TYPES:
        say(f"{action_type.value}: building tables")
        train = build_success_table(Split.TRAIN, action_type, dataset_dir)
        evaluation = {
            name: build_success_table(split, action_type, dataset_dir)
            for name, split in splits
        }
        say(f"  {len(train):,} training rows, base rate {train['success'].mean():.4f}")
        model = train_success_model(action_type, train, evaluation)
        suite.models[action_type.value] = model
        if action_type is ActionType.CARRY:
            suite.retention_base_rate = measure_retention_base_rate(train)
        for name, report in model.reports.items():
            say(
                f"  {name:18s} Brier {report.brier:.5f}  "
                f"AUC {report.roc_auc if report.roc_auc is not None else float('nan'):.4f}  "
                f"ECE {report.ece:.4f}"
            )

    return suite
