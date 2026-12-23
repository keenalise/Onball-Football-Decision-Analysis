"""Stratified error analysis for `DQ` (CONTEXT.md §13.5).

A single mean `DQ` hides the ways the metric can be wrong. §13.5 names the
stratifications that matter -- pitch zone, visible-opponent count, action type,
score state, position -- and, crucially, names a failure mode already observed
in this project's earlier prototype:

> **defenders and goalkeepers scoring highest because safe play is low-variance**

That is the thing to look for first. A metric that ranks centre-backs above
playmakers is measuring risk aversion, not decision quality, and it would do so
while looking perfectly reasonable in aggregate. §13.5 requires it to be "either
corrected by role-conditioned normalisation or reported honestly", so this
module measures the effect and :func:`role_normalise` provides the correction,
with the raw and corrected numbers reported side by side.

**Why role normalisation is not applied by default.** Subtracting a positional
mean removes any genuine difference in decision quality between positions along
with the artefact. That is a real cost: if defenders *do* make better decisions
on average, normalisation erases the finding. So the raw metric stays primary
and the normalised one is reported alongside it, with this trade-off stated
rather than buried in a helper function.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.features import geometry as geo

#: Broad position groups. StatsBomb records ~24 specific positions; collapsing
#: them keeps each group large enough to estimate a mean, and the groups are the
#: ones the failure mode is stated in terms of.
POSITION_GROUPS: dict[str, tuple[str, ...]] = {
    "goalkeeper": ("Goalkeeper",),
    "defender": (
        "Right Back",
        "Left Back",
        "Center Back",
        "Right Center Back",
        "Left Center Back",
        "Right Wing Back",
        "Left Wing Back",
    ),
    "midfielder": (
        "Center Midfield",
        "Right Center Midfield",
        "Left Center Midfield",
        "Defensive Midfield",
        "Right Defensive Midfield",
        "Left Defensive Midfield",
        "Center Attacking Midfield",
        "Right Attacking Midfield",
        "Left Attacking Midfield",
        "Right Midfield",
        "Left Midfield",
    ),
    "forward": (
        "Center Forward",
        "Right Center Forward",
        "Left Center Forward",
        "Right Wing",
        "Left Wing",
        "Secondary Striker",
    ),
}

#: Reverse lookup, built once.
POSITION_TO_GROUP: dict[str, str] = {
    position: group for group, members in POSITION_GROUPS.items() for position in members
}

#: Thirds of the pitch, by x coordinate, from the acting team's perspective.
THIRD_BOUNDARIES: tuple[float, float] = (
    geo.PITCH_LENGTH / 3.0,
    2.0 * geo.PITCH_LENGTH / 3.0,
)


def position_group(position: str) -> str:
    """Collapse a StatsBomb position to a broad group, or ``"other"``."""
    return POSITION_TO_GROUP.get(str(position), "other")


def pitch_third(x: float) -> str:
    """Which third of the pitch a coordinate falls in."""
    if x < THIRD_BOUNDARIES[0]:
        return "own"
    if x < THIRD_BOUNDARIES[1]:
        return "middle"
    return "final"


@dataclass(frozen=True)
class Stratum:
    """One slice of the data and what `DQ` looks like inside it."""

    dimension: str
    value: str
    n: int
    mean: float
    std: float
    #: Standard error of the mean, so the reader can tell a real gap from noise.
    standard_error: float
    fraction_positive: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "dimension": self.dimension,
            "value": self.value,
            "n": self.n,
            "mean": round(self.mean, 6),
            "std": round(self.std, 6),
            "standard_error": round(self.standard_error, 6),
            "fraction_positive": round(self.fraction_positive, 6),
        }


def stratify(
    frame: pd.DataFrame,
    dimension: str,
    *,
    value_column: str = "dq",
    min_rows: int = 100,
) -> list[Stratum]:
    """Mean `DQ` within each level of one column.

    Strata below ``min_rows`` are dropped rather than reported: a mean over a
    handful of actions is noise wearing a number's clothes.
    """
    if dimension not in frame:
        raise KeyError(f"{dimension!r} is not a column of this frame")
    out: list[Stratum] = []
    for value, group in frame.groupby(dimension, sort=True):
        values = group[value_column].to_numpy(dtype=float)
        values = values[np.isfinite(values)]
        if len(values) < min_rows:
            continue
        out.append(
            Stratum(
                dimension=dimension,
                value=str(value),
                n=len(values),
                mean=float(values.mean()),
                std=float(values.std()),
                standard_error=float(values.std() / np.sqrt(len(values))),
                fraction_positive=float((values > 0).mean()),
            )
        )
    return out


@dataclass(frozen=True)
class PositionBiasResult:
    """Whether `DQ` rewards risk aversion rather than decision quality.

    The prototype failure mode is specific: defenders and goalkeepers at the top
    because safe play is low-variance. ``defensive_advantage`` is the gap between
    the defensive groups' mean `DQ` and the attacking groups', in `DQ` units; a
    clearly positive value is the failure mode showing itself.
    """

    strata: list[Stratum]
    defensive_advantage: float
    #: Gap expressed in pooled standard errors, so "clearly" has a meaning.
    advantage_in_standard_errors: float
    ranking: list[str]

    @property
    def failure_mode_present(self) -> bool:
        """Defensive groups above attacking ones by more than 2 standard errors."""
        return bool(
            np.isfinite(self.advantage_in_standard_errors)
            and self.advantage_in_standard_errors > 2.0
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "strata": [s.as_dict() for s in self.strata],
            "defensive_advantage": round(self.defensive_advantage, 6),
            "advantage_in_standard_errors": round(self.advantage_in_standard_errors, 3),
            "failure_mode_present": self.failure_mode_present,
            "ranking_best_first": self.ranking,
        }


def position_bias(
    frame: pd.DataFrame,
    *,
    value_column: str = "dq",
    group_column: str = "position_group",
    min_rows: int = 100,
) -> PositionBiasResult:
    """Test for the known failure mode: safe positions scoring highest."""
    strata = stratify(frame, group_column, value_column=value_column, min_rows=min_rows)
    by_group = {s.value: s for s in strata}
    defensive = [by_group[g] for g in ("goalkeeper", "defender") if g in by_group]
    attacking = [by_group[g] for g in ("midfielder", "forward") if g in by_group]

    if not defensive or not attacking:
        return PositionBiasResult(
            strata=strata,
            defensive_advantage=float("nan"),
            advantage_in_standard_errors=float("nan"),
            ranking=[s.value for s in sorted(strata, key=lambda s: -s.mean)],
        )

    defensive_mean = float(np.mean([s.mean for s in defensive]))
    attacking_mean = float(np.mean([s.mean for s in attacking]))
    pooled_error = float(
        np.sqrt(sum(s.standard_error**2 for s in defensive + attacking))
    )
    advantage = defensive_mean - attacking_mean
    return PositionBiasResult(
        strata=strata,
        defensive_advantage=advantage,
        advantage_in_standard_errors=(
            advantage / pooled_error if pooled_error > 0 else float("nan")
        ),
        ranking=[s.value for s in sorted(strata, key=lambda s: -s.mean)],
    )


def role_normalise(
    frame: pd.DataFrame,
    *,
    value_column: str = "dq",
    group_column: str = "position_group",
) -> pd.Series:
    """Subtract each position group's mean `DQ`.

    The correction §13.5 offers for the positional failure mode. **It is not
    free**: it removes any genuine difference in decision quality between
    positions along with the artefact, so a defender who really does choose
    better than a winger is normalised back to average. Report it beside the raw
    metric, never instead of it.
    """
    means = frame.groupby(group_column)[value_column].transform("mean")
    return frame[value_column] - means


@dataclass
class ErrorAnalysisReport:
    """Every stratification §13.5 asks for, in one object."""

    split: str
    by_dimension: dict[str, list[Stratum]] = field(default_factory=dict)
    position: PositionBiasResult | None = None
    notes: list[str] = field(default_factory=list)

    def as_dict(self) -> dict[str, Any]:
        return {
            "split": self.split,
            "by_dimension": {
                name: [s.as_dict() for s in strata]
                for name, strata in self.by_dimension.items()
            },
            "position_bias": None if self.position is None else self.position.as_dict(),
            "notes": self.notes,
        }

    def verdict(self) -> str:
        if self.position is None:
            return "position bias not evaluated"
        if self.position.failure_mode_present:
            return (
                "FAILURE MODE PRESENT: defensive positions score "
                f"{self.position.defensive_advantage:+.5f} above attacking ones "
                f"({self.position.advantage_in_standard_errors:.1f} standard errors). "
                "DQ is partly measuring risk aversion."
            )
        return (
            "positional failure mode not detected "
            f"(gap {self.position.defensive_advantage:+.5f}, "
            f"{self.position.advantage_in_standard_errors:.1f} standard errors)"
        )


def prepare(frame: pd.DataFrame) -> pd.DataFrame:
    """Add the derived stratification columns §13.5 needs.

    Expects `DQ` already joined to identity and candidate geometry.
    """
    out = frame.copy()
    if "position" in out:
        out["position_group"] = out["position"].map(position_group)
    if "origin_x" in out:
        out["pitch_third"] = out["origin_x"].map(pitch_third)
    if "n_visible_opponents" in out:
        out["visibility_band"] = pd.cut(
            out["n_visible_opponents"],
            bins=[-0.1, 4, 6, 8, 11],
            labels=["0-4", "5-6", "7-8", "9-11"],
        ).astype(str)
    return out


def analyse(
    frame: pd.DataFrame,
    *,
    split: str,
    value_column: str = "dq",
    min_rows: int = 100,
) -> ErrorAnalysisReport:
    """Run every stratification that the frame supports."""
    prepared = prepare(frame)
    report = ErrorAnalysisReport(split=split)

    for dimension in ("position_group", "pitch_third", "visibility_band", "action_type"):
        if dimension not in prepared:
            report.notes.append(f"{dimension} unavailable in this frame")
            continue
        report.by_dimension[dimension] = stratify(
            prepared, dimension, value_column=value_column, min_rows=min_rows
        )

    if "position_group" in prepared:
        report.position = position_bias(
            prepared, value_column=value_column, min_rows=min_rows
        )
    return report
