"""Cross-domain transfer with the visibility confound controlled (RQ4 / O8).

RQ4 asks whether the metric transfers from men's international football to
women's. The corpus makes that question harder than it looks, because the two
domains differ in **data quality as well as football**: women's matches show a
mean of 7.11 visible opponents against men's 8.33, and 23.7% of their frames see
fewer than six against 11.3% `[MEASURED]` (CONTEXT.md §7.3). Broadcast camera
coverage is systematically worse for women's football.

So a raw cross-domain difference in `DQ` is uninterpretable. It mixes:

1. genuine differences in how the game is played, and
2. the fact that the model simply sees less of one domain.

CONTEXT.md §18.3 is explicit that reporting (2) as if it were (1) "would be a
real harm", and §13.2 requires RQ4 to be answered "visibility-matched". This
module does that by **post-stratification**: the cross-domain sample is
reweighted so its visible-opponent distribution matches the in-domain one, and
the raw and reweighted gaps are reported side by side. The difference between
them is the share of the apparent domain gap that is an artefact of coverage.

**What this cannot do.** Reweighting equalises the *marginal* distribution of
visible opponents. It cannot fix a frame that saw eight opponents in a women's
match being a systematically different kind of observation from one that saw
eight in a men's match — if the camera also frames differently, or misses
different players, matching the count does not match the information. That
residual is unmeasurable from this data and belongs in the limitations, not in a
confidence interval.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.evaluation.metrics import bootstrap_ci

#: Visibility strata used for matching. Coarse enough that every stratum holds
#: enough rows in both domains to carry a weight.
VISIBILITY_BINS: tuple[int, ...] = (4, 6, 8, 11)

#: A stratum contributing fewer rows than this in either domain is dropped from
#: the matched comparison rather than carrying a wild weight.
MIN_STRATUM_ROWS: int = 200


class NoOverlapError(RuntimeError):
    """The two domains share no visibility stratum with enough data."""


def visibility_stratum(n_visible: np.ndarray) -> np.ndarray:
    """Label each row with its visibility band.

    Bands are exclusive at the lower edge and inclusive at the upper, so the
    label states the counts actually contained: with bins (4, 6, 8, 11) the
    second band is ``"5-6"``, not ``"4-6"``. Getting that wrong would put an
    off-by-one into every published stratum table.
    """
    values = np.asarray(n_visible, dtype=float)
    labels = np.empty(len(values), dtype=object)
    lower = -1
    for upper in VISIBILITY_BINS:
        selected = (values > lower) & (values <= upper)
        first = max(lower + 1, 0)
        labels[selected] = str(upper) if first == upper else f"{first}-{upper}"
        lower = upper
    labels[values > VISIBILITY_BINS[-1]] = f">{VISIBILITY_BINS[-1]}"
    return labels


@dataclass(frozen=True)
class StratumComparison:
    """One visibility band compared across the two domains."""

    stratum: str
    reference_n: int
    target_n: int
    reference_mean: float
    target_mean: float
    #: Share of the reference domain's rows in this band. The matching weight.
    reference_share: float

    @property
    def gap(self) -> float:
        return self.target_mean - self.reference_mean

    def as_dict(self) -> dict[str, Any]:
        return {
            "stratum": self.stratum,
            "reference_n": self.reference_n,
            "target_n": self.target_n,
            "reference_mean": round(self.reference_mean, 8),
            "target_mean": round(self.target_mean, 8),
            "gap": round(self.gap, 8),
            "reference_share": round(self.reference_share, 6),
        }


@dataclass
class CrossDomainResult:
    """The raw and visibility-matched comparison between two domains."""

    value_column: str
    reference_domain: str
    target_domain: str
    reference_n: int = 0
    target_n: int = 0
    reference_mean_visible: float = 0.0
    target_mean_visible: float = 0.0
    raw_reference_mean: float = 0.0
    raw_target_mean: float = 0.0
    matched_target_mean: float = 0.0
    strata: list[StratumComparison] = field(default_factory=list)
    dropped_strata: list[str] = field(default_factory=list)
    gap_ci: tuple[float, float] | None = None
    notes: list[str] = field(default_factory=list)

    @property
    def raw_gap(self) -> float:
        return self.raw_target_mean - self.raw_reference_mean

    @property
    def matched_gap(self) -> float:
        return self.matched_target_mean - self.raw_reference_mean

    @property
    def gap_is_significant(self) -> bool:
        """Whether the raw gap is distinguishable from zero at all.

        The gate on every attribution below. Without an interval excluding zero
        there is no gap to decompose, and a ratio taken over one that straddles
        zero produces arbitrary percentages -- an earlier version of this module
        printed "1952% of the gap disappears" for a gap whose interval ran from
        -4.9e-04 to +1.6e-04.
        """
        if self.gap_ci is None:
            return False
        low, high = self.gap_ci
        return bool(low > 0.0 or high < 0.0)

    @property
    def share_explained_by_visibility(self) -> float | None:
        """Fraction of the raw gap removed by matching, or None.

        None unless the raw gap is significant *and* matching moved it towards
        zero. When matching moves the gap further from zero the quantity is not
        a "share explained" at all -- coverage was masking the gap rather than
        creating it -- and :attr:`matching_widens_the_gap` reports that instead.
        """
        if not self.gap_is_significant:
            return None
        if abs(self.matched_gap) > abs(self.raw_gap):
            return None
        return float((self.raw_gap - self.matched_gap) / self.raw_gap)

    @property
    def matching_widens_the_gap(self) -> bool:
        """Matching moved the gap away from zero: coverage was hiding it."""
        return bool(
            self.gap_is_significant and abs(self.matched_gap) > abs(self.raw_gap)
        )

    def as_dict(self) -> dict[str, Any]:
        return {
            "value_column": self.value_column,
            "reference_domain": self.reference_domain,
            "target_domain": self.target_domain,
            "reference_n": self.reference_n,
            "target_n": self.target_n,
            "reference_mean_visible_opponents": round(self.reference_mean_visible, 4),
            "target_mean_visible_opponents": round(self.target_mean_visible, 4),
            "raw_reference_mean": round(self.raw_reference_mean, 8),
            "raw_target_mean": round(self.raw_target_mean, 8),
            "raw_gap": round(self.raw_gap, 8),
            "matched_target_mean": round(self.matched_target_mean, 8),
            "matched_gap": round(self.matched_gap, 8),
            "gap_is_significant": self.gap_is_significant,
            "matching_widens_the_gap": self.matching_widens_the_gap,
            "share_of_gap_explained_by_visibility": (
                None
                if self.share_explained_by_visibility is None
                else round(self.share_explained_by_visibility, 6)
            ),
            "gap_ci": (
                None
                if self.gap_ci is None
                else [round(self.gap_ci[0], 8), round(self.gap_ci[1], 8)]
            ),
            "strata": [s.as_dict() for s in self.strata],
            "dropped_strata": self.dropped_strata,
            "notes": self.notes,
        }

    def verdict(self) -> str:
        """A summary that does not let a data artefact read as a football finding.

        Refuses to attribute anything when the raw gap's interval includes zero,
        which is the common case for a metric that transfers well.
        """
        if not self.gap_is_significant:
            interval = (
                "no interval could be computed"
                if self.gap_ci is None
                else f"95% CI [{self.gap_ci[0]:+.2e}, {self.gap_ci[1]:+.2e}] includes zero"
            )
            return (
                f"no domain gap distinguishable from zero ({interval}); "
                "nothing to attribute to visibility or to football"
            )
        if self.matching_widens_the_gap:
            return (
                f"matching WIDENS the gap, from {self.raw_gap:+.2e} to "
                f"{self.matched_gap:+.2e}: worse coverage in the target domain was "
                "masking the difference, not causing it"
            )
        share = self.share_explained_by_visibility
        assert share is not None
        if share >= 0.5:
            return (
                f"{share:.0%} of the gap disappears once visibility is matched: "
                "substantially a data-coverage artefact, not a football difference"
            )
        return (
            f"only {share:.0%} of the gap is explained by visibility; "
            f"a matched gap of {self.matched_gap:+.2e} remains"
        )


def compare_domains(
    reference: pd.DataFrame,
    target: pd.DataFrame,
    *,
    value_column: str = "dq",
    visibility_column: str = "n_visible_opponents",
    group_column: str = "match_id",
    reference_domain: str = "men",
    target_domain: str = "women",
    min_stratum_rows: int = MIN_STRATUM_ROWS,
    seed: int = 42,
) -> CrossDomainResult:
    """Compare a metric across domains, raw and visibility-matched.

    Args:
        reference: The domain whose visibility distribution is matched *to*.
        target: The domain being reweighted.
        value_column: The metric being compared.
        visibility_column: Per-row visible-opponent count.
        group_column: Resampling unit for the interval (matches, never actions).
    """
    result = CrossDomainResult(
        value_column=value_column,
        reference_domain=reference_domain,
        target_domain=target_domain,
        reference_n=len(reference),
        target_n=len(target),
    )
    if reference.empty or target.empty:
        result.notes.append("one domain is empty")
        return result

    result.reference_mean_visible = float(reference[visibility_column].mean())
    result.target_mean_visible = float(target[visibility_column].mean())
    result.raw_reference_mean = float(reference[value_column].mean())
    result.raw_target_mean = float(target[value_column].mean())

    reference_strata = visibility_stratum(reference[visibility_column].to_numpy())
    target_strata = visibility_stratum(target[visibility_column].to_numpy())

    comparisons: list[StratumComparison] = []
    usable_weight = 0.0
    weighted_total = 0.0
    for stratum in sorted(set(reference_strata) | set(target_strata)):
        in_reference = reference_strata == stratum
        in_target = target_strata == stratum
        if in_reference.sum() < min_stratum_rows or in_target.sum() < min_stratum_rows:
            result.dropped_strata.append(
                f"{stratum} (reference {int(in_reference.sum())}, "
                f"target {int(in_target.sum())})"
            )
            continue
        share = float(in_reference.sum() / len(reference))
        reference_mean = float(reference.loc[in_reference, value_column].mean())
        target_mean = float(target.loc[in_target, value_column].mean())
        comparisons.append(
            StratumComparison(
                stratum=stratum,
                reference_n=int(in_reference.sum()),
                target_n=int(in_target.sum()),
                reference_mean=reference_mean,
                target_mean=target_mean,
                reference_share=share,
            )
        )
        usable_weight += share
        weighted_total += share * target_mean

    if not comparisons:
        raise NoOverlapError(
            "no visibility stratum has enough rows in both domains; "
            f"dropped: {result.dropped_strata}"
        )
    result.strata = comparisons
    # Renormalise over the strata that survived, so a dropped band does not
    # silently shrink the matched mean toward zero.
    result.matched_target_mean = weighted_total / usable_weight

    if group_column in target:
        per_group = target.groupby(group_column)[value_column].mean().to_numpy()
        if per_group.size >= 3:
            low, high = bootstrap_ci(
                per_group - result.raw_reference_mean, seed=seed
            )
            result.gap_ci = (low, high)
        else:
            result.notes.append(
                f"only {per_group.size} groups in the target domain; no interval"
            )
    return result
