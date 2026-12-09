"""Leakage guards for the train/validation/test assignment.

These tests exist because leakage produces *good-looking* results that are
worthless, and it is almost impossible to detect after the fact. Per AGENTS.md
§2.4 the controls must be tested, not assumed.

Tests marked ``needs_data`` run against the downloaded corpus; the rest are pure
and run anywhere.
"""

from __future__ import annotations

import pytest

from beyond_the_result.data import splits
from beyond_the_result.data.splits import Split, UnassignedCompetitionError
from beyond_the_result.data.statsbomb import MatchRef


def _match(comp: str, season: str, date: str = "2022-01-01", mid: str = "1") -> MatchRef:
    return MatchRef(match_id=mid, competition=comp, season=season, gender="male", date=date)


# --------------------------------------------------------------------------- #
# Pure tests
# --------------------------------------------------------------------------- #


def test_every_assignment_is_a_valid_split() -> None:
    for comp, split in splits.SPLIT_ASSIGNMENT.items():
        assert isinstance(split, Split), comp


def test_unassigned_competition_raises_rather_than_defaulting() -> None:
    """A silent default would contaminate a split without anyone noticing."""
    with pytest.raises(UnassignedCompetitionError):
        splits.split_for(_match("Invented League", "2099/2100"))


def test_every_exclusion_has_a_recorded_reason() -> None:
    excluded = {c for c, s in splits.SPLIT_ASSIGNMENT.items() if s is Split.EXCLUDED}
    assert excluded == set(splits.EXCLUSION_REASONS), (
        "every excluded competition must document why it was excluded"
    )


def test_partition_assigns_each_match_exactly_once() -> None:
    matches = [
        _match("FIFA World Cup", "2022", mid="a"),
        _match("UEFA Euro", "2024", mid="b"),
        _match("Women's World Cup", "2023", mid="c"),
    ]
    grouped = splits.partition(matches)
    assigned = [m for ms in grouped.values() for m in ms]
    assert len(assigned) == len(matches)
    assert {m.match_id for m in assigned} == {"a", "b", "c"}


def test_train_and_eval_splits_are_disjoint() -> None:
    assert not (splits.TRAIN_SPLITS & splits.EVAL_SPLITS)


def test_cross_domain_split_is_women_only_by_design() -> None:
    """RQ4 compares men's training to women's evaluation; mixing defeats the point."""
    cross = [c for c, s in splits.SPLIT_ASSIGNMENT.items() if s is Split.TEST_CROSS_DOMAIN]
    assert cross, "cross-domain split must not be empty"
    assert all("Women" in c for c in cross), cross


# --------------------------------------------------------------------------- #
# Tests against the real corpus
# --------------------------------------------------------------------------- #


@pytest.fixture(scope="module")
def inventory() -> list[MatchRef]:
    sb = pytest.importorskip("beyond_the_result.data.statsbomb")
    try:
        return sb.load_match_inventory(include_excluded=True)
    except sb.StatsBombDataError as exc:  # pragma: no cover - depends on local data
        pytest.skip(f"corpus not available: {exc}")


@pytest.mark.needs_data
def test_every_downloaded_competition_has_an_assignment(inventory: list[MatchRef]) -> None:
    """Guards against a new competition silently appearing in the corpus."""
    unassigned = sorted({m.competition_season for m in inventory} - set(splits.SPLIT_ASSIGNMENT))
    assert not unassigned, f"unassigned competitions in the corpus: {unassigned}"


@pytest.mark.needs_data
def test_no_match_appears_in_two_splits(inventory: list[MatchRef]) -> None:
    grouped = splits.partition(inventory)
    seen: dict[str, Split] = {}
    for split, matches in grouped.items():
        for m in matches:
            assert m.match_id not in seen, (
                f"match {m.match_id} in both {seen.get(m.match_id)} and {split}"
            )
            seen[m.match_id] = split


@pytest.mark.needs_data
def test_in_domain_test_is_strictly_later_than_training(inventory: list[MatchRef]) -> None:
    """The core temporal-leakage guard: no training match may postdate a test match."""
    grouped = splits.partition(inventory)
    train_latest = splits.latest_date(grouped[Split.TRAIN])
    test_earliest = splits.earliest_date(grouped[Split.TEST_IN_DOMAIN])
    assert train_latest and test_earliest
    assert train_latest < test_earliest, (
        f"temporal leakage: training runs to {train_latest} but in-domain testing "
        f"starts {test_earliest}"
    )


@pytest.mark.needs_data
def test_validation_is_later_than_training(inventory: list[MatchRef]) -> None:
    grouped = splits.partition(inventory)
    train_latest = splits.latest_date(grouped[Split.TRAIN])
    val_earliest = splits.earliest_date(grouped[Split.VALIDATION])
    assert train_latest and val_earliest
    assert train_latest < val_earliest, (
        f"training runs to {train_latest} but validation starts {val_earliest}"
    )


@pytest.mark.needs_data
def test_all_splits_are_non_empty(inventory: list[MatchRef]) -> None:
    summary = splits.summarise(inventory)
    for split in (
        Split.TRAIN,
        Split.VALIDATION,
        Split.TEST_IN_DOMAIN,
        Split.TEST_CROSS_DOMAIN,
    ):
        assert summary.counts[split] > 0, f"{split} is empty"


@pytest.mark.needs_data
def test_training_split_is_men_only(inventory: list[MatchRef]) -> None:
    """Women's football is held out entirely so RQ4 is a genuine transfer test."""
    grouped = splits.partition(inventory)
    genders = {m.gender for m in grouped[Split.TRAIN]}
    assert genders == {"male"}, genders
