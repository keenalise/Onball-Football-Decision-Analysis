"""Experiment E5: how model quality degrades as the camera sees less.

MODEL_RESEARCH.md §12.2 calls this the project's core claim, and §6.3 the
argument behind it. StatsBomb 360 shows a mean of 8.00 of 11 opponents and only
7.0% of frames are complete `[MEASURED]`. A raster representation cannot
distinguish *empty* from *unseen*, so in the 93% of frames that are incomplete
it is asserting that unobserved space is free space. A set representation makes
no such claim: an unseen player is simply not an element.

If that argument is right, the prediction is specific and falsifiable: **as
visibility falls, a set model should lose less than a representation that
conflates the two.** This module measures that rather than asserting it.

**A linear slope turned out to be the wrong summary, and the data said so.**
The first run of this analysis fitted a least-squares slope of skill against
visible-opponent count and reported it as the headline. The measured curve is
not monotonic -- it is U-shaped. On the in-domain test split, skill is 0.384 at
0-4 visible opponents, falls to 0.319 at 8, and returns to 0.383 at 10-11
`[MEASURED]`. A straight line through that is close to meaningless, and its sign
duly flipped between splits. So :attr:`DegradationCurve.is_monotonic` is computed
and the slope is reported **only** as a diagnostic, flagged invalid when the
curve bends. The stratum table is the result; the slope is not.

The U shape has a plain reading. Few visible opponents mostly means the ball is
in a quiet area -- short, safe passes with nobody near, completion 0.86 and easy
to predict. Many visible opponents means the camera resolved a congested scene
and the model has what it needs. The middle is the hard case: enough congestion
to matter, not enough visibility to resolve it, and the completion rate dips to
0.81 because these are genuinely contested passes.

Three cautions are built in rather than left to the reader:

1. Strata differ in base rate as well as visibility, and Brier depends on the
   base rate. So the **skill score against each stratum's own base rate** is
   reported next to raw Brier; the raw numbers alone would conflate "harder to
   predict" with "less visible".
2. Visibility is confounded with competition, and in this corpus with gender
   (CONTEXT.md records the camera-coverage disparity that confounds RQ4). A
   degradation curve computed across splits would measure the confound. Call
   this **within one split**.
3. **This is an observational comparison, not an occlusion experiment.** Low
   visibility in StatsBomb 360 is not randomly assigned: poorly-seen decisions
   are *different decisions*, not the same decisions seen worse. No
   base-rate adjustment fixes that, because the situations themselves differ.
   The experiment that does hold the situation fixed is **E6**: artificially
   occluding full DFL tracking data, where the same decision can be scored at
   several visibility levels. E5 motivates E6; it cannot substitute for it.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np

from beyond_the_result.evaluation.metrics import (
    MetricInputError,
    brier_score,
    expected_calibration_error,
    roc_auc,
)

#: Upper bounds for visible-opponent strata, chosen so each holds enough rows to
#: estimate a Brier score. Opponents (not all players) are the quantity the
#: argument is about: it is the defenders you cannot see that make a pass look
#: safer than it is.
DEFAULT_BINS: tuple[int, ...] = (4, 6, 7, 8, 9, 11)


@dataclass(frozen=True)
class Stratum:
    """One visibility band's performance for one model."""

    label: str
    lower: int
    upper: int
    n: int
    base_rate: float
    brier: float
    ece: float
    roc_auc: float | None
    #: Brier skill against *this stratum's own* base rate, so a stratum that is
    #: simply harder does not read as a model failure.
    skill: float
    mean_visible: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "label": self.label,
            "lower": self.lower,
            "upper": self.upper,
            "n": self.n,
            "base_rate": round(self.base_rate, 6),
            "brier": round(self.brier, 6),
            "skill": round(self.skill, 6),
            "ece": round(self.ece, 6),
            "roc_auc": None if self.roc_auc is None else round(self.roc_auc, 6),
            "mean_visible": round(self.mean_visible, 3),
        }


@dataclass(frozen=True)
class DegradationCurve:
    """One model's performance across visibility strata, within one split."""

    model: str
    split: str
    strata: list[Stratum]
    #: Change in Brier per additional opponent *not* visible. Positive means the
    #: model gets worse as the camera sees less. **Only interpretable when
    #: `is_monotonic` is True** -- see the module docstring.
    brier_slope: float
    #: Same, for the base-rate-adjusted skill score. Negative means skill falls.
    skill_slope: float

    @property
    def worst(self) -> Stratum | None:
        return min(self.strata, key=lambda s: s.skill) if self.strata else None

    @property
    def best(self) -> Stratum | None:
        return max(self.strata, key=lambda s: s.skill) if self.strata else None

    @property
    def is_monotonic(self) -> bool:
        """Whether skill moves in one direction across the strata.

        When it does not, a linear slope is not a summary of anything and must
        not be reported as one. The measured curves on this corpus are U-shaped,
        so this is False in practice -- which is the finding, not a defect.
        """
        if len(self.strata) < 3:
            return True
        ordered = sorted(self.strata, key=lambda s: s.mean_visible)
        steps = np.diff([s.skill for s in ordered])
        return bool(np.all(steps >= 0) or np.all(steps <= 0))

    @property
    def slope_is_interpretable(self) -> bool:
        return self.is_monotonic

    @property
    def worst_visibility_stratum(self) -> Stratum | None:
        """The least-visible stratum, regardless of how it scored.

        This is the band the occlusion argument is actually about, so it is
        named separately from `worst` (which is the lowest-*skill* band).
        """
        if not self.strata:
            return None
        return min(self.strata, key=lambda s: s.mean_visible)

    @property
    def skill_range(self) -> float:
        """Skill lost between the most- and least-visible stratum."""
        if not self.strata:
            return 0.0
        best, worst = self.best, self.worst
        assert best is not None and worst is not None
        return best.skill - worst.skill

    def as_dict(self) -> dict[str, Any]:
        return {
            "model": self.model,
            "split": self.split,
            "is_monotonic": self.is_monotonic,
            "slope_is_interpretable": self.slope_is_interpretable,
            "brier_slope_per_opponent_unseen": round(self.brier_slope, 6),
            "skill_slope_per_opponent_unseen": round(self.skill_slope, 6),
            "skill_range": round(self.skill_range, 6),
            "skill_at_lowest_visibility": (
                None
                if self.worst_visibility_stratum is None
                else round(self.worst_visibility_stratum.skill, 6)
            ),
            "strata": [s.as_dict() for s in self.strata],
        }


def _bin_edges(bins: tuple[int, ...]) -> list[tuple[int, int]]:
    """Turn upper bounds into inclusive ``(lower, upper)`` pairs."""
    edges: list[tuple[int, int]] = []
    lower = 0
    for upper in bins:
        edges.append((lower, upper))
        lower = upper + 1
    return edges


def degradation_curve(
    *,
    model: str,
    split: str,
    y_true: np.ndarray,
    y_prob: np.ndarray,
    visible_opponents: np.ndarray,
    bins: tuple[int, ...] = DEFAULT_BINS,
    min_rows: int = 200,
) -> DegradationCurve:
    """Stratify one model's predictions by how many opponents the camera saw.

    Args:
        visible_opponents: Per-row count of visible opponents.
        bins: Inclusive upper bounds of the strata.
        min_rows: Strata smaller than this are dropped rather than reported, as
            a Brier score over a handful of rows is noise.
    """
    truth = np.asarray(y_true, dtype=float).ravel()
    probability = np.asarray(y_prob, dtype=float).ravel()
    visibility = np.asarray(visible_opponents, dtype=float).ravel()
    if not (truth.size == probability.size == visibility.size):
        raise MetricInputError(
            f"mismatched lengths: {truth.size}, {probability.size}, {visibility.size}"
        )

    strata: list[Stratum] = []
    for lower, upper in _bin_edges(bins):
        selected = (visibility >= lower) & (visibility <= upper)
        n = int(selected.sum())
        if n < min_rows:
            continue
        y = truth[selected]
        p = probability[selected]
        rate = float(y.mean())
        brier = brier_score(y, p)
        # Skill against this stratum's own base rate: it isolates the model's
        # contribution from the stratum simply being harder.
        reference = brier_score(y, np.full_like(p, rate))
        skill = 1.0 - brier / reference if reference > 0 else 0.0
        strata.append(
            Stratum(
                label=f"{lower}-{upper}" if lower != upper else str(lower),
                lower=lower,
                upper=upper,
                n=n,
                base_rate=rate,
                brier=brier,
                ece=expected_calibration_error(y, p),
                roc_auc=roc_auc(y, p),
                skill=skill,
                mean_visible=float(visibility[selected].mean()),
            )
        )

    brier_slope, skill_slope = _slopes(strata)
    return DegradationCurve(
        model=model,
        split=split,
        strata=strata,
        brier_slope=brier_slope,
        skill_slope=skill_slope,
    )


def _slopes(strata: list[Stratum]) -> tuple[float, float]:
    """Least-squares slope of Brier and skill against mean visible opponents.

    Reported per opponent **not** seen, so the sign reads the intuitive way: a
    positive Brier slope means losing visibility costs accuracy. Each stratum is
    weighted by its row count, so a thin extreme band cannot dominate.
    """
    if len(strata) < 2:
        return 0.0, 0.0
    x = np.array([s.mean_visible for s in strata])
    weights = np.array([s.n for s in strata], dtype=float)
    brier = np.array([s.brier for s in strata])
    skill = np.array([s.skill for s in strata])

    def weighted_slope(y: np.ndarray) -> float:
        mean_x = np.average(x, weights=weights)
        mean_y = np.average(y, weights=weights)
        variance = np.average((x - mean_x) ** 2, weights=weights)
        if variance <= 0:
            return 0.0
        covariance = np.average((x - mean_x) * (y - mean_y), weights=weights)
        return float(covariance / variance)

    # Negate: the slopes above are per opponent *seen*.
    return -weighted_slope(brier), -weighted_slope(skill)


def compare_degradation(
    curves: list[DegradationCurve],
) -> dict[str, Any]:
    """Rank models by how gracefully they degrade, within one split.

    The ranking is on ``skill_range`` -- skill lost between the most- and
    least-visible stratum -- rather than on absolute score, because the claim
    being tested is about robustness to occlusion, not about who is best overall.
    A model can be the most accurate and still the most fragile.
    """
    if not curves:
        return {"models": [], "most_robust": None}
    splits = {c.split for c in curves}
    if len(splits) > 1:
        raise ValueError(
            f"degradation must be compared within one split, got {sorted(splits)}: "
            "visibility is confounded with competition and gender (CONTEXT.md)"
        )
    ordered = sorted(curves, key=lambda c: c.skill_range)
    return {
        "split": ordered[0].split,
        # Ordered by skill lost across the visibility range, smallest first.
        # These are point estimates with NO interval attached, so they rank the
        # models but do not establish that one is more robust than another
        # (AGENTS.md §2.6). The stratum-level paired comparison does that.
        "ranked_by_skill_range": [c.model for c in ordered],
        "all_monotonic": all(c.is_monotonic for c in ordered),
        "models": [c.as_dict() for c in ordered],
    }


def stratum_mask(
    visible_opponents: np.ndarray, lower: int, upper: int
) -> np.ndarray:
    """Boolean selector for one visibility band.

    Exists so the paired comparison in ``scripts/train_set_models.py`` can be run
    *inside* a stratum. Ranking models by ``skill_range`` gives point estimates
    with no interval, which AGENTS.md §2.6 does not accept as evidence. Asking
    "in the least-visible band, does this model beat the baseline, and is the
    interval clear of zero?" is a question a paired match-level bootstrap can
    actually answer.
    """
    visibility = np.asarray(visible_opponents, dtype=float).ravel()
    return (visibility >= lower) & (visibility <= upper)
