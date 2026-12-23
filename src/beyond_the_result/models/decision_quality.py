"""Action value ``Q`` and decision quality ``DQ`` over the full candidate menu.

The project's central quantity (CONTEXT.md §12):

    Q(s,a)  = P(succ|s,a) * V(s_succ)  +  (1 - P(succ|s,a)) * V(s_fail)
    DQ(s,a) = Q(s,a)  -  E_{a' ~ pi_ref}[ Q(s,a') ]

Everything here is arithmetic over three fitted components. There is no model in
this module, deliberately: `DQ` has **no ground truth**, so making it a learned
quantity would make it unvalidatable, and the decomposition exists precisely so
each input *is* separately validatable (AGENTS.md §3).

**What the failure branch is worth, and why it is negative.** Expected Threat is
defined for the team in possession attacking towards x = 120. If a move fails,
the opposition usually has the ball near where the move was aimed, and they
attack the other way -- so from our point of view that state is worth
*minus* their threat from the mirrored location:

    V(s_fail) = -xT(PITCH_LENGTH - x, PITCH_WIDTH - y)

Treating a turnover as worth zero instead would make every risky action look
free, which is the same class of error that inflated the xT surface in Phase 2
(PROGRESS.md issue 15). ``TurnoverModel`` keeps the choice explicit and
ablatable.

**Why the reference is distributional, not the maximum.** `max` over a menu of
*noisy* estimates is biased upward, so nearly every real decision scores
negative; the project's own earlier prototype did exactly this, and Kang and
Narasimhan (2026) reach the same conclusion independently. The primary reference
is the **pi_ref-weighted mean**; `p75` and `max` are computed only so the bias
can be demonstrated (CONTEXT.md §12, §13.4).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.features import geometry as geo
from beyond_the_result.features.action_menu import ActionType
from beyond_the_result.models.success import SuccessSuite
from beyond_the_result.models.xt import ExpectedThreat

#: Value of a state in which a goal has just been scored.
GOAL_VALUE: float = 1.0

#: Reference-policy aggregations. ``mean`` is primary; the others exist to show
#: the upward bias of taking a maximum over noisy estimates.
REFERENCE_MODES: tuple[str, ...] = ("mean", "p75", "max")


class ReferenceModeError(ValueError):
    """An unknown reference-policy aggregation was requested."""


@dataclass(frozen=True)
class TurnoverModel:
    """What a failed action is worth, from the acting team's point of view.

    Attributes:
        mirror: Value the opposition's threat from the mirrored location and
            negate it. The principled default.
        discount: Scale applied to the mirrored threat. 1.0 treats the
            opposition's threat as exactly as costly as ours is valuable; lower
            values encode that a turnover is not instantly symmetric (the
            defence is usually still organised). An ablation axis.
        shot_recovery: Where the ball goes after a missed shot. A save or a miss
            usually restarts with the keeper, so the opposition's threat is
            near-zero rather than high. Expressed as a fraction of the mirrored
            value so the choice stays visible.
    """

    mirror: bool = True
    discount: float = 1.0
    shot_recovery: float = 0.25

    def value(
        self, xt: ExpectedThreat, x: np.ndarray, y: np.ndarray, is_shot: np.ndarray
    ) -> np.ndarray:
        """Value of the post-failure state for each candidate."""
        if not self.mirror:
            return np.zeros(len(x), dtype=np.float64)
        mirrored = xt_at(xt, geo.PITCH_LENGTH - np.asarray(x), geo.PITCH_WIDTH - np.asarray(y))
        scale = np.where(np.asarray(is_shot, dtype=bool), self.shot_recovery, 1.0)
        return -self.discount * scale * mirrored

    def as_dict(self) -> dict[str, Any]:
        return {
            "mirror": self.mirror,
            "discount": self.discount,
            "shot_recovery": self.shot_recovery,
        }


def xt_at(xt: ExpectedThreat, x: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Vectorised lookup of the fitted xT surface.

    Public because the independence test needs threat-added -- xT at the target
    minus xT at the origin -- to show that `DQ` is not a restatement of xT.
    """
    grid = xt.value_grid()
    xs = np.clip(
        (np.asarray(x, dtype=float) / geo.PITCH_LENGTH * xt.n_x).astype(int), 0, xt.n_x - 1
    )
    ys = np.clip(
        (np.asarray(y, dtype=float) / geo.PITCH_WIDTH * xt.n_y).astype(int), 0, xt.n_y - 1
    )
    return grid[xs, ys]


@dataclass(frozen=True)
class QConfig:
    """Choices that turn three fitted components into an action value."""

    turnover: TurnoverModel = field(default_factory=TurnoverModel)
    #: Aggregation used for the primary DQ. Always report `mean` as headline.
    reference_mode: str = "mean"

    def __post_init__(self) -> None:
        if self.reference_mode not in REFERENCE_MODES:
            raise ReferenceModeError(
                f"unknown reference mode {self.reference_mode!r}; "
                f"choose from {list(REFERENCE_MODES)}"
            )


def action_type_of(frame: pd.DataFrame) -> np.ndarray:
    """Recover each row's action type from the one-hot feature columns.

    The dataset stores the type as four booleans; everything downstream needs it
    as a label, and decoding it in one place keeps the mapping single-sourced.
    """
    out = np.empty(len(frame), dtype=object)
    out[:] = ""
    for action_type in ActionType:
        column = f"action_type_{action_type.value}"
        if column in frame:
            out[frame[column].to_numpy(dtype=bool)] = action_type.value
    return out


def success_probabilities(frame: pd.DataFrame, suite: SuccessSuite) -> np.ndarray:
    """P(success) for every candidate row, dispatched by action type."""
    types = action_type_of(frame)
    out = np.full(len(frame), np.nan, dtype=np.float64)
    for action_type in ActionType:
        selected = types == action_type.value
        if not selected.any():
            continue
        out[selected] = suite.predict(frame.loc[selected], action_type)
    if np.isnan(out).any():
        missing = int(np.isnan(out).sum())
        raise KeyError(
            f"{missing} candidate rows got no success probability; "
            "an action type in the data has no model and no policy"
        )
    return out


def drop_excluded_candidates(
    frame: pd.DataFrame, suite: SuccessSuite
) -> pd.DataFrame:
    """Remove candidates the success suite declines to score.

    Currently only ``retain`` under ``RetainPolicy(mode="exclude")``. This is the
    "pass-only vs full menu" ablation CONTEXT.md §13.4 asks for, and it has to
    actually shrink the menu: leaving retain in with a fallback probability
    would accept the flag while changing nothing, which is worse than refusing
    it.
    """
    if not suite.retain.excluded:
        return frame
    keep = action_type_of(frame) != ActionType.RETAIN.value
    return frame.loc[keep].reset_index(drop=True)


def action_values(
    frame: pd.DataFrame,
    suite: SuccessSuite,
    xt: ExpectedThreat,
    config: QConfig | None = None,
) -> pd.DataFrame:
    """Compute ``Q`` for every candidate row.

    Returns the input keys plus ``p_success``, ``v_success``, ``v_failure`` and
    ``q_value``. The intermediate columns are kept because a `Q` that looks wrong
    is almost always one of them being wrong, and Phase 2 showed how costly an
    unexamined value surface is.

    Candidates the suite excludes are dropped first, so an excluded option does
    not contribute to the reference expectation either.
    """
    cfg = config or QConfig()
    frame = drop_excluded_candidates(frame, suite)
    types = action_type_of(frame)
    is_shot = types == ActionType.SHOOT.value

    probability = success_probabilities(frame, suite)
    target_x = frame["target_x"].to_numpy(dtype=float)
    target_y = frame["target_y"].to_numpy(dtype=float)

    # Success: a converted shot is a goal; anything else leaves the ball at the
    # candidate's target with possession retained.
    v_success = np.where(is_shot, GOAL_VALUE, xt_at(xt, target_x, target_y))
    v_failure = cfg.turnover.value(xt, target_x, target_y, is_shot)

    q = probability * v_success + (1.0 - probability) * v_failure
    return pd.DataFrame(
        {
            "match_id": frame["match_id"].to_numpy(),
            "event_id": frame["event_id"].to_numpy(),
            "candidate_index": frame["candidate_index"].to_numpy(),
            "action_type": types,
            "observed": frame["observed"].to_numpy(dtype=bool)
            if "observed" in frame
            else np.zeros(len(frame), dtype=bool),
            "p_success": probability,
            "v_success": v_success,
            "v_failure": v_failure,
            "q_value": q,
        }
    )


def reference_value(
    q: np.ndarray, weights: np.ndarray | None, mode: str = "mean"
) -> float:
    """Aggregate one decision's menu into a single reference value.

    Args:
        q: Action values for every candidate in the menu.
        weights: ``pi_ref`` probabilities. None means uniform, which CONTEXT.md
            §25 records as **wrong** for the headline result -- a uniform average
            over a menu containing implausible options inflates every score --
            and is permitted only for the ablation that demonstrates it.
        mode: One of :data:`REFERENCE_MODES`.
    """
    if q.size == 0:
        return 0.0
    if mode == "max":
        return float(q.max())
    if mode == "p75":
        return float(np.percentile(q, 75))
    if mode != "mean":
        raise ReferenceModeError(f"unknown reference mode {mode!r}")
    if weights is None:
        return float(q.mean())
    total = float(weights.sum())
    if total <= 0:
        return float(q.mean())
    return float(np.dot(q, weights) / total)


@dataclass
class DecisionQualityReport:
    """What a `DQ` computation produced, and under which assumptions."""

    n_decisions: int = 0
    n_candidates: int = 0
    mean_menu_size: float = 0.0
    reference_mode: str = "mean"
    retain_policy: dict[str, Any] = field(default_factory=dict)
    turnover: dict[str, Any] = field(default_factory=dict)
    uniform_reference: bool = False
    dq_mean: float = 0.0
    dq_std: float = 0.0
    fraction_positive: float = 0.0
    #: Mean DQ of the action actually played, by action type.
    by_action_type: dict[str, float] = field(default_factory=dict)

    def as_dict(self) -> dict[str, Any]:
        return {
            "n_decisions": self.n_decisions,
            "n_candidates": self.n_candidates,
            "mean_menu_size": round(self.mean_menu_size, 3),
            "reference_mode": self.reference_mode,
            "uniform_reference": self.uniform_reference,
            "retain_policy": self.retain_policy,
            "turnover": self.turnover,
            "dq_mean": round(self.dq_mean, 6),
            "dq_std": round(self.dq_std, 6),
            "fraction_positive": round(self.fraction_positive, 6),
            "by_action_type": {k: round(v, 6) for k, v in self.by_action_type.items()},
        }


def decision_quality(
    values: pd.DataFrame,
    *,
    selection: np.ndarray | None = None,
    mode: str = "mean",
) -> pd.DataFrame:
    """Compute ``DQ`` for every candidate, grouped by decision.

    Args:
        values: Output of :func:`action_values`.
        selection: ``pi_ref`` probability per row, aligned to ``values``. None
            falls back to a uniform reference -- permitted only for the ablation
            that shows why it is wrong.
        mode: Reference aggregation.

    Returns:
        ``values`` plus ``reference_value`` and ``dq``.
    """
    if mode not in REFERENCE_MODES:
        raise ReferenceModeError(f"unknown reference mode {mode!r}")
    out = values.copy()
    out["pi_ref"] = (
        np.full(len(out), np.nan) if selection is None else np.asarray(selection, dtype=float)
    )

    references = np.empty(len(out), dtype=np.float64)
    q_all = out["q_value"].to_numpy(dtype=float)
    weights_all = out["pi_ref"].to_numpy(dtype=float)
    # Positional groups: candidates of one decision are contiguous in the
    # dataset, but nothing downstream may rely on that, so group explicitly.
    groups = out.groupby(["match_id", "event_id"], sort=False).indices
    for index in groups.values():
        weights = None if selection is None else weights_all[index]
        references[index] = reference_value(q_all[index], weights, mode)
    out["reference_value"] = references
    out["dq"] = out["q_value"] - out["reference_value"]
    return out


def summarise(
    scored: pd.DataFrame,
    *,
    mode: str = "mean",
    retain_policy: dict[str, Any] | None = None,
    turnover: dict[str, Any] | None = None,
    uniform_reference: bool = False,
) -> DecisionQualityReport:
    """Summarise a scored menu, reporting the assumptions alongside the numbers."""
    played = scored[scored["observed"]]
    n_decisions = scored.groupby(["match_id", "event_id"], sort=False).ngroups
    report = DecisionQualityReport(
        n_decisions=n_decisions,
        n_candidates=len(scored),
        mean_menu_size=len(scored) / n_decisions if n_decisions else 0.0,
        reference_mode=mode,
        retain_policy=retain_policy or {},
        turnover=turnover or {},
        uniform_reference=uniform_reference,
    )
    if not played.empty:
        dq = played["dq"].to_numpy(dtype=float)
        report.dq_mean = float(dq.mean())
        report.dq_std = float(dq.std())
        report.fraction_positive = float((dq > 0).mean())
        report.by_action_type = {
            str(k): float(v)
            for k, v in played.groupby("action_type")["dq"].mean().items()
        }
    return report
