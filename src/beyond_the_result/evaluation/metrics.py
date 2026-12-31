"""Probabilistic evaluation metrics.

Calibration is the priority here, not ranking. ``Q̂`` is a weighted sum of
probabilities, so a success model that ranks well but is systematically
over-confident corrupts every downstream decision-quality score even though its
ROC-AUC looks excellent (MODEL_RESEARCH.md §13.1).

Accuracy is deliberately **not** provided. Predicting "complete" for every pass
scores 82.2% on this corpus `[MEASURED]` and is worthless; offering the number
would invite someone to report it.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
from sklearn.metrics import log_loss as _sk_log_loss
from sklearn.metrics import roc_auc_score as _sk_roc_auc

#: Clipping bound for probabilities before taking logs, so a confident wrong
#: prediction yields a large-but-finite loss rather than infinity.
_EPS = 1e-15


class MetricInputError(ValueError):
    """Inputs to a metric were malformed in a way that would silently mislead."""


def _validate(y_true: np.ndarray, y_prob: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    y_true = np.asarray(y_true).ravel()
    y_prob = np.asarray(y_prob, dtype=float).ravel()
    if y_true.shape != y_prob.shape:
        raise MetricInputError(f"shape mismatch: {y_true.shape} vs {y_prob.shape}")
    if y_true.size == 0:
        raise MetricInputError("empty input")
    if not np.all((y_prob >= 0.0) & (y_prob <= 1.0)):
        raise MetricInputError("probabilities must lie in [0, 1]")
    unique = set(np.unique(y_true).tolist())
    if not unique <= {0, 1}:
        raise MetricInputError(f"y_true must be binary, found {sorted(unique)}")
    return y_true.astype(int), y_prob


def brier_score(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean squared error of the predicted probability. Lower is better.

    The primary metric for this project: it is a *proper scoring rule*, so it is
    minimised only by honest probabilities, and it penalises both miscalibration
    and poor discrimination.
    """
    y_true, y_prob = _validate(y_true, y_prob)
    return float(np.mean((y_prob - y_true) ** 2))


def log_loss(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Binary cross-entropy. Punishes confident mistakes far harder than Brier."""
    y_true, y_prob = _validate(y_true, y_prob)
    return float(_sk_log_loss(y_true, np.clip(y_prob, _EPS, 1 - _EPS), labels=[0, 1]))


def roc_auc(y_true: np.ndarray, y_prob: np.ndarray) -> float | None:
    """Ranking quality. None when only one class is present, where AUC is undefined.

    Returning None rather than raising keeps per-stratum reporting simple: some
    strata legitimately contain only one outcome.
    """
    y_true, y_prob = _validate(y_true, y_prob)
    if len(np.unique(y_true)) < 2:
        return None
    return float(_sk_roc_auc(y_true, y_prob))


def calibration_in_the_large(y_true: np.ndarray, y_prob: np.ndarray) -> float:
    """Mean predicted probability minus observed base rate.

    Zero is perfect. Positive means the model is systematically over-confident.
    The cheapest possible calibration check, and the first one to look at.
    """
    y_true, y_prob = _validate(y_true, y_prob)
    return float(np.mean(y_prob) - np.mean(y_true))


@dataclass(frozen=True)
class CalibrationBin:
    """One bin of a reliability diagram."""

    lower: float
    upper: float
    count: int
    mean_predicted: float
    observed_rate: float

    @property
    def gap(self) -> float:
        return self.mean_predicted - self.observed_rate


def calibration_curve(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10
) -> list[CalibrationBin]:
    """Reliability diagram as equal-width bins. Empty bins are omitted."""
    y_true, y_prob = _validate(y_true, y_prob)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    # Bin index per sample; the final edge is inclusive so p == 1.0 lands in the last bin.
    idx = np.clip(np.digitize(y_prob, edges[1:-1], right=False), 0, n_bins - 1)
    bins: list[CalibrationBin] = []
    for b in range(n_bins):
        mask = idx == b
        n = int(mask.sum())
        if n == 0:
            continue
        bins.append(
            CalibrationBin(
                lower=float(edges[b]),
                upper=float(edges[b + 1]),
                count=n,
                mean_predicted=float(np.mean(y_prob[mask])),
                observed_rate=float(np.mean(y_true[mask])),
            )
        )
    return bins


def expected_calibration_error(
    y_true: np.ndarray, y_prob: np.ndarray, *, n_bins: int = 10
) -> float:
    """Count-weighted mean absolute gap between confidence and accuracy.

    Guo et al. (2017), 'On Calibration of Modern Neural Networks', ICML.
    """
    bins = calibration_curve(y_true, y_prob, n_bins=n_bins)
    total = sum(b.count for b in bins)
    if total == 0:
        return 0.0
    return float(sum(b.count * abs(b.gap) for b in bins) / total)


@dataclass(frozen=True)
class ProbabilisticReport:
    """Full evaluation of one probabilistic classifier."""

    name: str
    n: int
    base_rate: float
    brier: float
    log_loss: float
    roc_auc: float | None
    calibration_in_the_large: float
    ece: float
    #: Brier of a model that always predicts the training base rate. The floor any
    #: useful model must beat; reporting a Brier without it is uninformative.
    brier_baseline: float
    bins: list[CalibrationBin] = field(default_factory=list, repr=False)

    @property
    def brier_skill_score(self) -> float:
        """1 - brier/brier_baseline. Positive means better than predicting the base rate."""
        if self.brier_baseline == 0:
            return 0.0
        return float(1.0 - self.brier / self.brier_baseline)

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "n": self.n,
            "base_rate": round(self.base_rate, 6),
            "brier": round(self.brier, 6),
            "brier_baseline": round(self.brier_baseline, 6),
            "brier_skill_score": round(self.brier_skill_score, 6),
            "log_loss": round(self.log_loss, 6),
            "roc_auc": None if self.roc_auc is None else round(self.roc_auc, 6),
            "calibration_in_the_large": round(self.calibration_in_the_large, 6),
            "ece": round(self.ece, 6),
            "bins": [
                {
                    "lower": round(b.lower, 3),
                    "upper": round(b.upper, 3),
                    "count": b.count,
                    "mean_predicted": round(b.mean_predicted, 6),
                    "observed_rate": round(b.observed_rate, 6),
                }
                for b in self.bins
            ],
        }


def evaluate_probabilistic(
    name: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    *,
    n_bins: int = 10,
    baseline_rate: float | None = None,
) -> ProbabilisticReport:
    """Evaluate a probabilistic classifier end to end.

    Args:
        baseline_rate: Base rate for the reference model. Defaults to the base
            rate of ``y_true`` itself. Pass the **training** base rate when
            evaluating on a held-out split, so the reference does not get to peek
            at the test distribution.
    """
    y_true_arr, y_prob_arr = _validate(y_true, y_prob)
    observed = float(np.mean(y_true_arr))
    ref = observed if baseline_rate is None else float(baseline_rate)
    return ProbabilisticReport(
        name=name,
        n=int(y_true_arr.size),
        base_rate=observed,
        brier=brier_score(y_true_arr, y_prob_arr),
        log_loss=log_loss(y_true_arr, y_prob_arr),
        roc_auc=roc_auc(y_true_arr, y_prob_arr),
        calibration_in_the_large=calibration_in_the_large(y_true_arr, y_prob_arr),
        ece=expected_calibration_error(y_true_arr, y_prob_arr, n_bins=n_bins),
        brier_baseline=brier_score(y_true_arr, np.full_like(y_prob_arr, ref)),
        bins=calibration_curve(y_true_arr, y_prob_arr, n_bins=n_bins),
    )


def bootstrap_ci(
    values: np.ndarray,
    *,
    n_resamples: int = 1000,
    confidence: float = 0.95,
    seed: int = 42,
) -> tuple[float, float]:
    """Percentile bootstrap interval for the mean of per-group values.

    Resample **groups** (matches), never individual actions: actions within a
    match are not independent, and resampling them would produce intervals far
    too narrow (MODEL_RESEARCH.md §13.4).
    """
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        raise MetricInputError("empty input")
    rng = np.random.default_rng(seed)
    means = np.array(
        [np.mean(rng.choice(values, size=values.size, replace=True)) for _ in range(n_resamples)]
    )
    alpha = (1.0 - confidence) / 2.0
    return float(np.quantile(means, alpha)), float(np.quantile(means, 1.0 - alpha))


# --------------------------------------------------------------------------- #
# Paired model comparison
# --------------------------------------------------------------------------- #


@dataclass(frozen=True)
class PairedComparison:
    """Whether one model really beats another, measured across matches.

    AGENTS.md §2.6 forbids claiming a win from two aggregate numbers. Actions
    within a match are correlated, so the unit of resampling is the **match**:
    each match contributes one mean Brier score per model, the difference is
    taken *within* the match (which cancels match difficulty), and the interval
    is a percentile bootstrap over matches.

    ``delta`` is ``challenger - incumbent``, so a **negative** value favours the
    challenger -- Brier is a loss.
    """

    incumbent: str
    challenger: str
    n_groups: int
    n_rows: int
    delta: float
    ci_low: float
    ci_high: float
    groups_favouring_challenger: int

    @property
    def challenger_wins(self) -> bool:
        """True only when the whole interval sits below zero."""
        return self.ci_high < 0.0

    @property
    def inconclusive(self) -> bool:
        return self.ci_low <= 0.0 <= self.ci_high

    def as_dict(self) -> dict[str, Any]:
        return {
            "incumbent": self.incumbent,
            "challenger": self.challenger,
            "n_groups": self.n_groups,
            "n_rows": self.n_rows,
            "delta_brier": round(self.delta, 6),
            "ci_low": round(self.ci_low, 6),
            "ci_high": round(self.ci_high, 6),
            "groups_favouring_challenger": self.groups_favouring_challenger,
            "challenger_wins": self.challenger_wins,
            "inconclusive": self.inconclusive,
        }

    def verdict(self) -> str:
        if self.challenger_wins:
            return f"{self.challenger} beats {self.incumbent}"
        if self.ci_low > 0.0:
            return f"{self.incumbent} beats {self.challenger}"
        return f"{self.challenger} vs {self.incumbent}: inconclusive"


def brier_by_group(
    y_true: np.ndarray, y_prob: np.ndarray, groups: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Mean Brier score within each group, plus the group labels.

    Returned in sorted group order so two models' per-group vectors align.
    """
    y_true_arr, y_prob_arr = _validate(y_true, y_prob)
    groups_arr = np.asarray(groups).ravel()
    if groups_arr.size != y_true_arr.size:
        raise MetricInputError(
            f"groups has {groups_arr.size} entries for {y_true_arr.size} rows"
        )
    squared = (y_prob_arr - y_true_arr) ** 2
    unique = np.unique(groups_arr)
    means = np.array([squared[groups_arr == g].mean() for g in unique])
    return means, unique


def compare_models(
    *,
    incumbent: str,
    challenger: str,
    y_true: np.ndarray,
    incumbent_prob: np.ndarray,
    challenger_prob: np.ndarray,
    groups: np.ndarray,
    n_resamples: int = 2000,
    confidence: float = 0.95,
    seed: int = 42,
) -> PairedComparison:
    """Paired, match-level bootstrap comparison of two models' Brier scores.

    Both models must have predicted the **same rows in the same order**, which is
    what makes the comparison paired: the difference is taken within each match,
    so a match that is simply hard cancels out instead of adding variance.
    """
    incumbent_by_group, unique = brier_by_group(y_true, incumbent_prob, groups)
    challenger_by_group, _ = brier_by_group(y_true, challenger_prob, groups)
    delta = challenger_by_group - incumbent_by_group
    low, high = bootstrap_ci(
        delta, n_resamples=n_resamples, confidence=confidence, seed=seed
    )
    return PairedComparison(
        incumbent=incumbent,
        challenger=challenger,
        n_groups=len(unique),
        n_rows=int(np.asarray(y_true).size),
        delta=float(delta.mean()),
        ci_low=low,
        ci_high=high,
        groups_favouring_challenger=int((delta < 0).sum()),
    )
