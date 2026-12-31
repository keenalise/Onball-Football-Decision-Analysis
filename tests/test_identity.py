"""Tests for the player-identity and realised-outcome tables.

The single most important assertion in this file is the one keeping identity out
of the feature set. AGENTS.md §2.4 forbids player identity as a model input --
a model that learns "elite players complete passes" and is then used to rate
elite players highly is circular -- while the Franks battery is *defined* at
player level. The boundary is "identity enters only at aggregation", and a test
is what keeps that from eroding.
"""

from __future__ import annotations

import pytest

from beyond_the_result.data import identity as ident
from beyond_the_result.features.extraction import ALL_COLUMNS, FEATURE_COLUMNS

# --------------------------------------------------------------------------- #
# The boundary
# --------------------------------------------------------------------------- #


def test_identity_columns_are_disjoint_from_the_feature_set() -> None:
    """The rule that stops the metric becoming a reputation score."""
    assert not set(ident.IDENTITY_COLUMNS) & set(FEATURE_COLUMNS)


def test_identity_columns_are_absent_from_the_candidate_dataset_entirely() -> None:
    """Not merely unused as features -- not present in the table at all."""
    assert not set(ident.IDENTITY_COLUMNS) & set(ALL_COLUMNS)


def test_no_feature_column_names_an_individual() -> None:
    """Matches identity markers only.

    Deliberately NOT a bare "team" substring: `is_teammate_target` and
    `n_visible_teammates` are geometry and visibility, not identity. A fuzzy
    pattern here would be the same false positive that `distance_to_goal` once
    triggered in the leakage tripwire (PROGRESS.md issue 14).
    """
    forbidden = ("player_", "_name", "player_id", "team_id", "team_name")
    offenders = [c for c in FEATURE_COLUMNS if any(f in c.lower() for f in forbidden)]
    assert offenders == []


# --------------------------------------------------------------------------- #
# Identity extraction
# --------------------------------------------------------------------------- #


def _event(player: dict | None = None, **kw) -> dict:
    base = {
        "id": "e1",
        "type": {"name": "Pass"},
        "team": {"id": 7, "name": "Team A"},
        "position": {"name": "Right Back"},
    }
    if player is not None:
        base["player"] = player
    base.update(kw)
    return base


def test_identity_is_extracted_from_an_event() -> None:
    out = ident.identity_for(_event({"id": 42, "name": "A Player"}), "m1")
    assert out is not None
    assert out.player_id == "42"
    assert out.player_name == "A Player"
    assert out.position == "Right Back"
    assert out.team_name == "Team A"


def test_an_event_with_no_player_yields_nothing() -> None:
    """Some events (period start, tactical shift) name no player."""
    assert ident.identity_for(_event(None), "m1") is None
    assert ident.identity_for(_event({"name": "No Id"}), "m1") is None


def test_identities_cover_only_on_ball_actions() -> None:
    events = [
        _event({"id": 1, "name": "A"}),
        {"id": "p", "type": {"name": "Pressure"}, "player": {"id": 2, "name": "B"}},
        {
            "id": "s",
            "type": {"name": "Shot"},
            "player": {"id": 3, "name": "C"},
            "team": {"id": 7},
        },
    ]
    out = list(ident.iter_identities(events, "m1"))
    assert [o.player_id for o in out] == ["1", "3"]


def test_identity_is_serialisable_with_the_declared_columns() -> None:
    out = ident.identity_for(_event({"id": 5, "name": "E"}), "m1")
    assert out is not None
    keys = set(out.as_dict())
    assert set(ident.IDENTITY_COLUMNS) <= keys
    assert {"match_id", "event_id"} <= keys


# --------------------------------------------------------------------------- #
# Minutes
# --------------------------------------------------------------------------- #


def test_clock_strings_parse_to_minutes() -> None:
    assert ident.parse_clock("71:23") == pytest.approx(71 + 23 / 60)
    assert ident.parse_clock("0:00") == pytest.approx(0.0)


def test_a_missing_or_malformed_clock_is_none_not_zero() -> None:
    """Zero would be a fabricated time."""
    assert ident.parse_clock(None) is None
    assert ident.parse_clock("") is None
    assert ident.parse_clock("not-a-clock") is None


def test_a_starter_who_finishes_plays_the_whole_match() -> None:
    """`to: null` means "still on at the final whistle", not "played nothing"."""
    positions = [{"from": "0:00", "to": None}]
    assert ident.minutes_from_positions(positions) == pytest.approx(90.0)


def test_a_substitute_plays_from_their_entry() -> None:
    positions = [{"from": "71:23", "to": None}]
    assert ident.minutes_from_positions(positions) == pytest.approx(
        90.0 - (71 + 23 / 60)
    )


def test_multiple_spells_are_summed() -> None:
    positions = [
        {"from": "0:00", "to": "30:00"},
        {"from": "60:00", "to": "75:00"},
    ]
    assert ident.minutes_from_positions(positions) == pytest.approx(45.0)


def test_an_unused_substitute_plays_nothing() -> None:
    assert ident.minutes_from_positions([]) == 0.0
    assert ident.minutes_from_positions(None) == 0.0


def test_a_missing_lineup_file_raises_rather_than_assuming_zero_minutes() -> None:
    """A zero denominator would make every rate infinite or zero."""
    with pytest.raises(ident.LineupUnavailableError):
        ident.load_minutes("definitely-not-a-match")


# --------------------------------------------------------------------------- #
# Realised outcome -- the straw-man baseline
# --------------------------------------------------------------------------- #


def test_goals_and_assists_per_90_uses_real_minutes() -> None:
    record = ident.RealisedOutcome(
        player_id="1", goals=3, assists=2, minutes=450.0, actions=300
    )
    assert record.goals_assists_per_90 == pytest.approx(1.0)


def test_a_player_with_no_minutes_rates_zero_not_infinity() -> None:
    record = ident.RealisedOutcome(player_id="1", goals=2, assists=0, minutes=0.0)
    assert record.goals_assists_per_90 == 0.0


def test_the_realised_outcome_record_is_serialisable() -> None:
    d = ident.RealisedOutcome(
        player_id="9", player_name="N", goals=1, assists=1, minutes=90.0
    ).as_dict()
    assert d["goals_assists_per_90"] == pytest.approx(2.0)
    assert d["player_id"] == "9"
