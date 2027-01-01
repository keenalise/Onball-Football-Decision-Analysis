"""Tests for better options, the tactical-foul rule and the replay video."""

from __future__ import annotations

import pandas as pd
import pytest

from beyond_the_result.evaluation import suggestions as sg
from beyond_the_result.evaluation import tactical_fouls as tf


def _menu() -> pd.DataFrame:
    rows = [  # type, played, likelihood, value, x, y
        ("pass", True, 0.20, 0.000, 60, 40),
        ("pass", False, 0.30, 0.010, 80, 40),
        ("carry", False, 0.20, 0.020, 70, 40),
        ("pass", False, 0.05, 0.090, 110, 40),  # best, but hardly anyone does it
        ("retain", False, 0.15, 0.050, 50, 40),  # assumed, never learned
        ("carry", False, 0.10, 0.001, 55, 40),  # better, but not clearly
    ]
    frame = pd.DataFrame(
        rows, columns=["action_type", "observed", "pi_ref", "q_value", "target_x", "target_y"]
    )
    return frame.assign(match_id="m", event_id="e", candidate_index=range(6), p_success=0.9, dq=-0.01)


def _played(**changes: object) -> pd.Series:
    base = {"action_type": "pass", "q_value": 0.0, "reference_value": 0.005, "end_x": 60, "end_y": 40}
    return pd.Series({**base, **changes})


def test_only_common_learned_and_clearly_better_options_are_suggested() -> None:
    found = sg.suggestions(_played(), _menu())
    assert found["candidate_index"].tolist() == [1, 2]  # the carry goes last
    assert found["number"].tolist() == [1, 2]


def test_the_choice_already_made_is_not_suggested_back() -> None:
    found = sg.suggestions(_played(end_x=78.0), _menu())
    assert found["candidate_index"].tolist() == [2]


@pytest.mark.parametrize(("restart", "expected"), [("Kick Off", [1]), ("Penalty", []), (None, [1, 2])])
def test_dead_balls_are_never_carried(restart: str | None, expected: list[int]) -> None:
    found = sg.suggestions(_played(restart=restart), _menu())
    assert found["candidate_index"].tolist() == expected


def test_no_suggestion_when_nothing_is_better() -> None:
    assert sg.suggestions(_played(q_value=0.5), _menu()).empty


def test_failed_or_poor_choices_need_one() -> None:
    frame = pd.DataFrame({"dq": [-1, 1, 1, 1], "success": [True, False, True, None]})
    assert sg.needs_suggestion(frame).tolist() == [True, True, False, False]


def test_check_compares_predictions_with_results() -> None:
    menu = pd.concat([_menu().assign(match_id=m, observed=lambda d: d.candidate_index == 2) for m in "ab"])
    outcomes = pd.DataFrame({"match_id": ["a", "b"], "event_id": "e", "success": [True, False]})
    result = sg.check(menu, outcomes, seed=0)
    assert result["worked_but_bad_choice"] == 1.0
    assert result["top_option_when_played"]["carry"]["gap"] == pytest.approx(0.4)


def _events(kind: str = "Regular Play", at: int = 5, x: float = 40.0, **detail: object) -> list[dict]:
    def event(i: str, name: str, team: int, second: int, where: list[float]) -> dict:
        return {
            "id": i, "type": {"name": name}, "period": 1, "possession": 3, "minute": 0,
            "second": second, "timestamp": f"00:00:{second:02d}.000", "location": where,
            "team": {"id": team, "name": str(team)}, "possession_team": {"id": 1, "name": "1"},
            "play_pattern": {"name": kind},
        }
    foul = event("f", "Foul Committed", 2, at, [x, 40.0])
    foul["foul_committed"] = detail
    return [event("p", "Pass", 1, 0, [50.0, 30.0]), foul]


def _frames(behind: int) -> dict:
    person = {"teammate": True, "actor": False, "keeper": False}
    spots = [{**person, "location": [10.0 + i, 40.0]} for i in range(behind)]
    keeper = {**person, "keeper": True, "location": [2.0, 40.0]}
    return {"f": {"freeze_frame": [*spots, keeper]}}


@pytest.mark.parametrize(
    ("events", "behind", "flagged"),
    [
        (_events(), 3, True),
        (_events(), 4, False),  # enough cover; the keeper is never counted
        (_events(at=11), 3, False),  # slow attack
        (_events(x=70.0), 3, False),  # too far from goal
        (_events("From Counter", at=30, x=70.0), 9, True),
    ],
)
def test_tactical_rule(events: list[dict], behind: int, flagged: bool) -> None:
    fouls = tf.find_fouls("m", events, _frames(behind))
    assert fouls["tactical"].tolist() == [flagged]


@pytest.mark.parametrize("detail", [{"type": {"name": "Handball"}}, {"penalty": True}, {"offensive": True}])
def test_other_kinds_of_foul_are_ignored(detail: dict) -> None:
    assert tf.find_fouls("m", _events(**detail), _frames(1)).empty
    assert tf.find_fouls("m", _events(), {}).empty  # no frame, no count


def test_lead_up_is_turned_round_to_the_fouling_side() -> None:
    foul = tf.find_fouls("m", _events(), _frames(1)).iloc[0]
    assert tf.lead_up(foul, _events()) == [(70.0, 50.0), (40.0, 40.0)]


@pytest.mark.parametrize("with_ffmpeg", [True, False])
def test_replay_is_a_playable_file(with_ffmpeg: bool, monkeypatch: pytest.MonkeyPatch) -> None:
    replay = pytest.importorskip("beyond_the_result.gui.replay")
    if not with_ffmpeg:
        monkeypatch.setattr(replay.shutil, "which", lambda _n: None)
    elif replay.shutil.which("ffmpeg") is None:
        pytest.skip("ffmpeg is not installed")
    scene = replay.Scene("t", ((10.0, 10.0), (50.0, 40.0)), replay.RED, "Failed")
    players = [{"location": [30.0, 30.0], "teammate": True, "actor": False}]
    data, kind = replay.render([scene], players)
    assert (b"ftyp" in data[:16], kind) == (True, "video/mp4") if with_ffmpeg else data[:3] == b"GIF"
    # A path that goes nowhere must not divide by zero.
    assert replay._along(((5.0, 5.0), (5.0, 5.0)), 0.5) == (5.0, 5.0)
