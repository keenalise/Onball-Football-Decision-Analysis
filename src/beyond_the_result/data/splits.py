"""Train / validation / test assignment.

This module is a **leakage guard**, not a convenience. Three properties are
enforced here and tested in ``tests/test_splits.py``:

1. **Splits are by competition-season, never by action.** Actions inside a
   possession are heavily autocorrelated, and possessions inside a match share
   teams, referee, pitch and tactical setup. Splitting at the action level leaks
   almost everything.
2. **The in-domain test set is strictly later in time than training.** A model
   that trains on 2024 and tests on 2020 has seen the future.
3. **The cross-domain test set is held out entirely** so RQ4 (does the metric
   transfer to women's football?) is answered on data the model never saw.

The assignment follows CONTEXT.md §10. Changing it requires a change-log entry
there, because every reported number depends on it.
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass
from enum import StrEnum

from beyond_the_result.data.statsbomb import MatchRef


class Split(StrEnum):
    TRAIN = "train"
    VALIDATION = "validation"
    TEST_IN_DOMAIN = "test_in_domain"
    TEST_CROSS_DOMAIN = "test_cross_domain"
    EXCLUDED = "excluded"


# Measured date ranges of the men's competitions in the corpus:
#
#   La Liga 2020/2021        2020-09-27 .. 2021-05-16   (35)
#   UEFA Euro 2020           2021-06-11 .. 2021-07-11   (51)
#   Ligue 1 2021/2022        2021-08-29 .. 2022-05-21   (26)
#   Ligue 1 2022/2023        2022-08-06 .. 2023-06-03   (32)
#   FIFA World Cup 2022      2022-11-20 .. 2022-12-18   (64)   <- inside Ligue 1 22/23
#   1. Bundesliga 2023/2024  2023-08-19 .. 2024-05-18   (34)
#   UEFA Euro 2024           2024-06-14 .. 2024-07-14   (51)
#
# The World Cup is played *during* the 2022/23 league season, so no temporal
# boundary can separate them. CONTEXT.md §10 originally put the World Cup in
# training and Ligue 1 2022/23 in validation, which leaks: training then ran to
# 2022-12-18 while validation began 2022-08-06. `tests/test_splits.py` caught it.
#
# The corrected design keeps every concurrent competition on the same side of
# each boundary, giving two clean cut points: 2023-06-03 and 2024-05-18.
SPLIT_ASSIGNMENT: dict[str, Split] = {
    # --- train: all men's football up to 2023-06-03 ---------------------------
    "La Liga 2020/2021": Split.TRAIN,
    "UEFA Euro 2020": Split.TRAIN,
    "Ligue 1 2021/2022": Split.TRAIN,
    "Ligue 1 2022/2023": Split.TRAIN,
    "FIFA World Cup 2022": Split.TRAIN,
    # --- validation: 2023-08-19 .. 2024-05-18, strictly after training --------
    "1. Bundesliga 2023/2024": Split.VALIDATION,
    # --- test, in-domain: 2024-06-14 onwards, strictly after validation -------
    "UEFA Euro 2024": Split.TEST_IN_DOMAIN,
    # --- test, cross-domain: women's football, RQ4 ----------------------------
    # No women's football appears in training, so this is a genuine transfer
    # test. Women's Euro 2022 predates the end of training, which is acceptable
    # here precisely because the model never sees women's data at all: the
    # question is domain transfer, not temporal extrapolation.
    "UEFA Women's Euro 2022": Split.TEST_CROSS_DOMAIN,
    "Women's World Cup 2023": Split.TEST_CROSS_DOMAIN,
    "UEFA Women's Euro 2025": Split.TEST_CROSS_DOMAIN,
    # --- excluded, with reasons recorded in EXCLUSION_REASONS -----------------
    "African Cup of Nations 2023": Split.EXCLUDED,
    "Major League Soccer 2023": Split.EXCLUDED,
}

EXCLUSION_REASONS: dict[str, str] = {
    "African Cup of Nations 2023": "advertises 360 coverage but ships 1 frame",
    "Major League Soccer 2023": "only 6 matches; too few to form a meaningful stratum",
}

#: The latest match date in any training competition, as an ISO date. Used to
#: assert that in-domain test matches really are later. Verified by test, not
#: asserted by hand.
TRAIN_SPLITS: frozenset[Split] = frozenset({Split.TRAIN})
EVAL_SPLITS: frozenset[Split] = frozenset(
    {Split.VALIDATION, Split.TEST_IN_DOMAIN, Split.TEST_CROSS_DOMAIN}
)


class UnassignedCompetitionError(KeyError):
    """A competition-season has no split assignment.

    Raised rather than silently defaulting: a new competition appearing in the
    corpus must be assigned deliberately, because a wrong guess silently
    contaminates either training or evaluation.
    """


def split_for(match: MatchRef) -> Split:
    """Return the split a match belongs to.

    Raises:
        UnassignedCompetitionError: if the competition-season is not in
            :data:`SPLIT_ASSIGNMENT`.
    """
    try:
        return SPLIT_ASSIGNMENT[match.competition_season]
    except KeyError:
        raise UnassignedCompetitionError(
            f"no split assigned for {match.competition_season!r}. "
            "Add it to SPLIT_ASSIGNMENT and record the change in CONTEXT.md §25."
        ) from None


@dataclass(frozen=True)
class SplitSummary:
    """Match counts per split, for reporting and for tests."""

    counts: dict[Split, int]
    competitions: dict[Split, list[str]]

    @property
    def total(self) -> int:
        return sum(self.counts.values())

    @property
    def usable(self) -> int:
        """Matches in a modelling split (everything except EXCLUDED)."""
        return self.total - self.counts.get(Split.EXCLUDED, 0)


def partition(matches: Iterable[MatchRef]) -> dict[Split, list[MatchRef]]:
    """Group matches by split. Every match is assigned exactly once."""
    out: dict[Split, list[MatchRef]] = {s: [] for s in Split}
    for match in matches:
        out[split_for(match)].append(match)
    return out


def summarise(matches: Iterable[MatchRef]) -> SplitSummary:
    """Match counts and competition lists per split."""
    grouped = partition(matches)
    return SplitSummary(
        counts={s: len(ms) for s, ms in grouped.items()},
        competitions={s: sorted({m.competition_season for m in ms}) for s, ms in grouped.items()},
    )


def latest_date(matches: Iterable[MatchRef]) -> str | None:
    """Latest ISO match date in a group, or None when no dates are present."""
    dates = [m.date for m in matches if m.date]
    return max(dates) if dates else None


def earliest_date(matches: Iterable[MatchRef]) -> str | None:
    """Earliest ISO match date in a group, or None when no dates are present."""
    dates = [m.date for m in matches if m.date]
    return min(dates) if dates else None
