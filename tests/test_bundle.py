"""Tests for the saved models and single-match scoring.

A restored bundle that scores *slightly* differently is the dangerous failure:
nothing crashes and every number looks plausible. So the round trip is asserted
exactly, and anything that would change what the inputs mean must refuse to load.
"""

from __future__ import annotations

import json
import pickle
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.data import identity as ident
from beyond_the_result.data.statsbomb import MatchRef
from beyond_the_result.evaluation import match_scoring as ms
from beyond_the_result.features.action_menu import ActionType, MenuConfig
from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models import bundle as bd
from beyond_the_result.models import selection as sel
from beyond_the_result.models.decision_quality import QConfig, TurnoverModel
from beyond_the_result.models.success import RetainPolicy, SuccessModel, SuccessSuite
from beyond_the_result.models.xt import ExpectedThreat


def _event(i: int, kind: str = "Pass") -> dict:
    x, y = 40.0 + 5 * i, 30.0 + 2 * i
    return {
        "id": f"e{i}",
        "type": {"name": kind},
        "period": 1,
        "minute": i,
        "second": 5,
        "location": [x, y],
        "play_pattern": {"name": "Regular Play"},
        "player": {"id": 100 + i, "name": f"Player {i}"},
        "team": {"id": 1, "name": "Home"},
        "position": {"name": "Center Midfield"},
        kind.lower(): {"end_location": [x + 10, y + 5]},
    }


def _frame(event: dict) -> dict:
    x, y = event["location"]
    def person(dx: float, dy: float, mate: bool, actor: bool = False) -> dict:
        return {"location": [x + dx, y + dy], "teammate": mate, "actor": actor, "keeper": False}
    return {
        "event_uuid": event["id"],
        "visible_area": [0, 0, 120, 0, 120, 80, 0, 80, 0, 0],
        "freeze_frame": [
            person(0, 0, True, True), person(10, 5, True), person(-8, 6, True),
            person(5, 2, False), person(12, -3, False),
        ],
    }


EVENTS = [_event(i, "Carry" if i % 3 == 0 else "Pass") for i in range(9)]
FRAMES = {e["id"]: _frame(e) for e in EVENTS[:-1]}  # the last action has no frame
MATCH = MatchRef("m1", "UEFA Euro", "2024", "male")


def _source() -> ms.MatchInput:
    return ms.MatchInput(match=MATCH, events=EVENTS, frames=FRAMES, note="")


@pytest.fixture(scope="module", params=["listwise", "binary"])
def models(request: pytest.FixtureRequest) -> bd.DecisionQualityModels:
    """Really fitted, if tiny, models: the round trip must cover real estimators."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    candidates = ms.match_candidates(MATCH, EVENTS, FRAMES)
    x = candidates[list(FEATURE_COLUMNS)].to_numpy(dtype=np.float32)
    labels = (candidates["target_x"] > candidates["target_x"].median()).to_numpy(dtype=int)
    estimator = HistGradientBoostingClassifier(max_iter=5, random_state=0).fit(x, labels)
    suite = SuccessSuite(retain=RetainPolicy(pressure_penalty=0.2), retention_base_rate=0.9)
    for kind in (ActionType.PASS, ActionType.CARRY):
        suite.models[kind.value] = SuccessModel(kind, estimator, 0.8, len(x))
    suite.models["shoot"] = SuccessModel(ActionType.SHOOT, None, 0.1, 3)
    if request.param == "listwise":
        policy = sel.train_listwise_selection(
            candidates, {"validation": candidates}, sel.ListwiseConfig(epochs=2, device="cpu")
        )
    else:
        policy = sel.train_binary_relevance_selection(candidates, {})
    return bd.DecisionQualityModels(
        suite=suite,
        xt=ExpectedThreat(value=np.random.default_rng(0).random((16, 12)) / 10),
        policy=policy,
        config=QConfig(turnover=TurnoverModel(discount=0.7)),
        menu=MenuConfig(space_grid_step=25.0),
        metadata={"random_seed": 0},
    )


def test_round_trip_scores_are_identical(models: bd.DecisionQualityModels, tmp_path: Path) -> None:
    bd.save_models(models, tmp_path)
    restored = bd.load_models(tmp_path)
    assert restored.config == models.config
    assert restored.menu == models.menu
    assert restored.suite.retain == models.suite.retain
    before = ms.score_match(_source(), models).options
    after = ms.score_match(_source(), restored).options
    pd.testing.assert_frame_equal(before, after, check_exact=True)
    assert json.loads((tmp_path / bd.MANIFEST_FILE).read_text())["random_seed"] == 0


@pytest.mark.parametrize(
    ("key", "value"),
    [
        ("feature_columns", list(reversed(FEATURE_COLUMNS))),
        ("format_version", -1),
        ("sklearn_version", "0.0"),
    ],
)
def test_incompatible_bundle_is_refused(
    models: bd.DecisionQualityModels, tmp_path: Path, key: str, value: object
) -> None:
    path = bd.save_models(models, tmp_path)
    payload = pickle.loads(path.read_bytes())
    payload["manifest"][key] = value
    path.write_bytes(pickle.dumps(payload))
    with pytest.raises(bd.BundleError):
        bd.load_models(tmp_path)


def test_missing_bundle_says_how_to_build_it(tmp_path: Path) -> None:
    with pytest.raises(bd.BundleError, match="--fit-only"):
        bd.load_models(tmp_path)


def test_one_row_per_played_action(models: bd.DecisionQualityModels) -> None:
    result = ms.score_match(_source(), models)
    assert list(result.decisions["event_id"]) == [e["id"] for e in EVENTS]
    assert result.decisions["player_name"].tolist() == [e["player"]["name"] for e in EVENTS]
    assert result.decisions_without_frame == 1
    assert result.decisions["dq"].notna().all()
    assert result.options.groupby("event_id")["pi_ref"].sum().to_numpy() == pytest.approx(1.0)


def test_identity_never_reaches_the_models(models: bd.DecisionQualityModels) -> None:
    """Renaming every player must change no score (AGENTS.md §2.4)."""
    renamed = [{**e, "player": {"id": 1, "name": "X"}} for e in EVENTS]
    other = ms.MatchInput(match=MATCH, events=renamed, frames=FRAMES, note="")
    pd.testing.assert_frame_equal(
        ms.score_match(_source(), models).options, ms.score_match(other, models).options
    )
    assert not set(ident.IDENTITY_COLUMNS) & set(ms.score_match(other, models).options)


def test_files_from_different_matches_are_refused(tmp_path: Path) -> None:
    events, frames = tmp_path / "x.json", tmp_path / "x_360.json"
    events.write_text(json.dumps(EVENTS))
    frames.write_text(json.dumps([{**FRAMES["e0"], "event_uuid": "elsewhere"}]))
    with pytest.raises(ms.MatchInputError, match="same match"):
        ms.load_match_files(events, frames)
    frames.write_text(json.dumps(list(FRAMES.values())))
    assert "unvalidated" in ms.load_match_files(events, frames).note
    events.write_text("{broken")
    with pytest.raises(ms.MatchInputError, match="cannot read"):
        ms.load_match_files(events, frames)
