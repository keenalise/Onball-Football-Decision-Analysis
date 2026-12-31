"""Ablations over the `DQ` definition (CONTEXT.md §13.4).

§13.4 names five axes. Three of them change only how a *already-scored* menu is
collapsed into a reference, so they need no model refitting at all -- the saved
candidate table already carries `q_value` and `pi_ref` per candidate:

===================== ==========================================================
Reference aggregation mean (primary) / p75 / max
Reference source      learned `pi_ref` vs uniform
Menu composition      full menu / pass-only / retain excluded
===================== ==========================================================

The other two -- freeze-frame features on/off, and temporal vs random splits --
change what the *components* are fitted on and are handled by
``scripts/run_ablations.py``, which refits them.

**Two of these ablations exist to demonstrate errors the project deliberately
avoided, not to find a better setting.**

- `max` is the definition the original proposal used: `V(chosen) - V(best
  alternative)`. CONTEXT.md §12 argues it is biased upward because the maximum
  over a menu of *noisy* estimates is itself noisy-high, so nearly every real
  decision scores negative. Reporting it is how that argument stops being an
  assertion.
- `uniform` is the reference CONTEXT.md §25 forbids as a headline. A flat
  average over a menu containing implausible options drags the reference down
  and inflates every `DQ`.

Neither is a candidate for the primary result. If either *were* to look better
on the meta-metrics, that would itself need explaining rather than adopting.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.evaluation import meta_metrics as meta
from beyond_the_result.models.decision_quality import REFERENCE_MODES, reference_value

#: Existing metrics each setting's `DQ` is correlated against. A setting that
#: discriminates only because it tracks one of these is measuring the situation.
COMPARISON_COLUMNS: tuple[str, ...] = (
    "xt_added",
    "q_value_metric",
    "goals_assists_per_90",
)

#: Action-type subsets §13.4's "pass-only vs full menu" axis ranges over.
MENU_PRESETS: dict[str, tuple[str, ...] | None] = {
    "full": None,
    "pass_only": ("pass",),
    "no_retain": ("pass", "carry", "shoot"),
    "no_shot": ("pass", "carry", "retain"),
}


@dataclass(frozen=True)
class AblationSetting:
    """One point in the ablation grid."""

    name: str
    #: How a decision's menu collapses to a reference value.
    reference_mode: str = "mean"
    #: False uses a uniform reference -- the setting §25 forbids as a headline.
    learned_policy: bool = True
    #: Action types retained in the menu. None keeps all.
    action_types: tuple[str, ...] | None = None
    #: Free-text reason this setting is in the grid.
    rationale: str = ""

    def __post_init__(self) -> None:
        if self.reference_mode not in REFERENCE_MODES:
            raise ValueError(
                f"unknown reference mode {self.reference_mode!r}; "
                f"choose from {list(REFERENCE_MODES)}"
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "reference_mode": self.reference_mode,
            "learned_policy": self.learned_policy,
            "action_types": list(self.action_types) if self.action_types else "all",
            "rationale": self.rationale,
        }


#: The grid §13.4 asks for. `baseline` is the configuration everything else is
#: compared against and must stay first.
DEFAULT_GRID: tuple[AblationSetting, ...] = (
    AblationSetting(
        name="baseline",
        rationale="learned pi_ref, mean reference, full menu -- the primary result",
    ),
    AblationSetting(
        name="reference_p75",
        reference_mode="p75",
        rationale="a demanding but not maximal reference",
    ),
    AblationSetting(
        name="reference_max",
        reference_mode="max",
        rationale=(
            "the original proposal's definition; included to demonstrate the "
            "upward bias of a maximum over noisy estimates (CONTEXT.md §12)"
        ),
    ),
    AblationSetting(
        name="uniform_reference",
        learned_policy=False,
        rationale=(
            "the reference CONTEXT.md §25 forbids as a headline; included to "
            "show what an unlearned policy does to DQ"
        ),
    ),
    AblationSetting(
        name="menu_pass_only",
        action_types=MENU_PRESETS["pass_only"],
        rationale="§13.4's pass-only vs full-menu axis",
    ),
    AblationSetting(
        name="menu_no_retain",
        action_types=MENU_PRESETS["no_retain"],
        rationale="drops the one option with no played instances",
    ),
    AblationSetting(
        name="menu_no_shot",
        action_types=MENU_PRESETS["no_shot"],
        rationale="drops the option whose success model has the least data",
    ),
)


def apply_setting(scored: pd.DataFrame, setting: AblationSetting) -> pd.DataFrame:
    """Recompute `DQ` for a scored candidate table under one setting.

    Takes ``q_value`` and ``pi_ref`` as given -- no model is refitted -- and
    changes only which candidates are in the menu and how the menu collapses.

    Decisions whose played action is filtered out of the menu are **dropped
    entirely**, not kept with a reference computed over options the player did
    not take. Scoring a shot against a pass-only menu would compare two
    different things.
    """
    frame = scored
    if setting.action_types is not None:
        frame = frame[frame["action_type"].isin(setting.action_types)]
    frame = frame.reset_index(drop=True)
    if frame.empty:
        return frame.assign(reference_value=[], dq=[])

    # A decision survives only if its played action survived the menu filter.
    groups = frame.groupby(["match_id", "event_id"], sort=False).indices
    observed = frame["observed"].to_numpy(dtype=bool)
    keep = np.zeros(len(frame), dtype=bool)
    for index in groups.values():
        if observed[index].any():
            keep[index] = True
    frame = frame.loc[keep].reset_index(drop=True)
    if frame.empty:
        return frame.assign(reference_value=[], dq=[])

    q = frame["q_value"].to_numpy(dtype=float)
    weights = frame["pi_ref"].to_numpy(dtype=float) if setting.learned_policy else None
    references = np.empty(len(frame), dtype=np.float64)
    for index in frame.groupby(["match_id", "event_id"], sort=False).indices.values():
        block_weights = None if weights is None else weights[index]
        references[index] = reference_value(q[index], block_weights, setting.reference_mode)

    out = frame.copy()
    out["reference_value"] = references
    out["dq"] = out["q_value"] - references
    return out


@dataclass
class AblationResult:
    """What one setting produced."""

    setting: AblationSetting
    split: str
    n_decisions: int = 0
    n_candidates: int = 0
    mean_menu_size: float = 0.0
    dq_mean: float = 0.0
    dq_std: float = 0.0
    fraction_positive: float = 0.0
    discrimination: meta.DiscriminationResult | None = None
    #: Independence is reported per setting because discrimination alone cannot
    #: choose a reference: a setting can discriminate between players superbly
    #: while measuring the *situations* they are in rather than their choices,
    #: and only the independence leg exposes that.
    independence: list[meta.IndependenceResult] = field(default_factory=list)
    by_action_type: dict[str, float] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)

    @property
    def measures_situation_not_choice(self) -> bool:
        """Discriminates well *and* tracks an existing situation-value metric.

        This is the pattern Franks et al. warn about and the reason all three
        legs are reported together. A setting that separates players cleanly
        while correlating strongly with threat-added or raw `Q` is separating
        them by the positions they occupy, not by how well they choose.
        """
        if self.discrimination is None or not self.independence:
            return False
        discriminates = self.discrimination.mean_correlation >= 0.5
        dependent = any(not i.is_independent for i in self.independence)
        return bool(discriminates and dependent)

    def as_dict(self) -> dict[str, Any]:
        return {
            "setting": self.setting.as_dict(),
            "split": self.split,
            "n_decisions": self.n_decisions,
            "n_candidates": self.n_candidates,
            "mean_menu_size": round(self.mean_menu_size, 3),
            "dq_mean": round(self.dq_mean, 8),
            "dq_std": round(self.dq_std, 8),
            "fraction_positive": round(self.fraction_positive, 6),
            "discrimination": (
                None if self.discrimination is None else self.discrimination.as_dict()
            ),
            "independence": [i.as_dict() for i in self.independence],
            "measures_situation_not_choice": self.measures_situation_not_choice,
            "by_action_type": {k: round(v, 8) for k, v in self.by_action_type.items()},
            "notes": self.notes,
        }


def run_setting(
    scored: pd.DataFrame,
    identity: pd.DataFrame,
    setting: AblationSetting,
    *,
    split: str,
    min_actions: int = meta.DEFAULT_MIN_ACTIONS,
    repeats: int = meta.DEFAULT_REPEATS,
    seed: int = 42,
) -> AblationResult:
    """Score one setting and run discrimination on the result.

    Args:
        scored: Candidate table with ``q_value``, ``pi_ref``, ``action_type``,
            ``observed``.
        identity: ``match_id``/``event_id``/``player_id``, joined after scoring.
        setting: The configuration to apply.
        split: Split name, for reporting.
    """
    recomputed = apply_setting(scored, setting)
    result = AblationResult(setting=setting, split=split)
    if recomputed.empty:
        result.notes.append("no candidates survived this setting")
        return result

    played = recomputed[recomputed["observed"]]
    n_decisions = recomputed.groupby(["match_id", "event_id"], sort=False).ngroups
    result.n_decisions = n_decisions
    result.n_candidates = len(recomputed)
    result.mean_menu_size = len(recomputed) / n_decisions if n_decisions else 0.0

    dq = played["dq"].to_numpy(dtype=float)
    result.dq_mean = float(dq.mean())
    result.dq_std = float(dq.std())
    result.fraction_positive = float((dq > 0).mean())
    result.by_action_type = {
        str(k): float(v) for k, v in played.groupby("action_type")["dq"].mean().items()
    }

    joined = played.merge(identity, on=["match_id", "event_id"], how="inner")
    if joined.empty:
        result.notes.append("no played action matched an identified player")
        return result
    try:
        result.discrimination = meta.discrimination(
            joined["dq"].to_numpy(),
            joined["player_id"].to_numpy(),
            min_actions=min_actions,
            repeats=repeats,
            seed=seed,
        )
    except meta.InsufficientPlayersError as exc:
        result.notes.append(f"discrimination: {exc}")

    comparisons = tuple(c for c in COMPARISON_COLUMNS if c in joined)
    if comparisons:
        try:
            result.independence = meta.independence(
                joined,
                value_column="dq",
                against=comparisons,
                player_column="player_id",
                min_actions=min_actions,
            )
        except meta.InsufficientPlayersError as exc:
            result.notes.append(f"independence: {exc}")
    else:
        result.notes.append("no comparison metrics available for independence")
    return result


def run_grid(
    scored: pd.DataFrame,
    identity: pd.DataFrame,
    *,
    split: str,
    grid: tuple[AblationSetting, ...] = DEFAULT_GRID,
    min_actions: int = meta.DEFAULT_MIN_ACTIONS,
    repeats: int = meta.DEFAULT_REPEATS,
    seed: int = 42,
    progress: Any = None,
) -> list[AblationResult]:
    """Run every setting in the grid on one split."""
    say = progress or (lambda _m: None)
    out = []
    for setting in grid:
        say(f"  {setting.name}")
        out.append(
            run_setting(
                scored,
                identity,
                setting,
                split=split,
                min_actions=min_actions,
                repeats=repeats,
                seed=seed,
            )
        )
    return out


def max_reference_bias(results: list[AblationResult]) -> dict[str, Any]:
    """Quantify the bias that motivated correcting the proposal's definition.

    CONTEXT.md §12 states that scoring against the *maximum* of a noisy menu
    makes almost every decision look negative. This turns that into a number by
    comparing the `max` setting against the `mean` baseline.
    """
    by_name = {r.setting.name: r for r in results}
    baseline = by_name.get("baseline")
    maximum = by_name.get("reference_max")
    if baseline is None or maximum is None:
        return {"available": False}
    return {
        "available": True,
        "mean_reference_fraction_positive": round(baseline.fraction_positive, 6),
        "max_reference_fraction_positive": round(maximum.fraction_positive, 6),
        "mean_reference_dq_mean": round(baseline.dq_mean, 8),
        "max_reference_dq_mean": round(maximum.dq_mean, 8),
        "shift_in_dq_mean": round(maximum.dq_mean - baseline.dq_mean, 8),
        "note": (
            "A maximum over noisy estimates is biased upward, so DQ scored "
            "against it is biased downward. CONTEXT.md §12."
        ),
    }
