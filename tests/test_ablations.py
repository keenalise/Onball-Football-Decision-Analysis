"""Tests for the `DQ` ablation grid (CONTEXT.md §13.4).

Two of these settings exist to *demonstrate* errors the project avoided, so the
machinery has to reproduce those errors faithfully:

1. A **maximum** reference must make essentially every played action score
   negative — that is the bias CONTEXT.md §12 corrected the proposal's
   definition to avoid.
2. A setting that discriminates between players while tracking an existing
   situation-value metric must be **flagged**, because discrimination alone
   would otherwise select exactly the worst reference.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.evaluation import ablations as abl
from beyond_the_result.evaluation import meta_metrics as meta


def _scored(
    n_decisions: int = 60,
    menu: int = 6,
    n_players: int = 12,
    seed: int = 0,
    skill: float = 0.0,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """A scored candidate table plus its identity table."""
    rng = np.random.default_rng(seed)
    rows = []
    identity = []
    for d in range(n_decisions):
        player = f"p{d % n_players}"
        # Situation quality varies by player, so a reference that tracks the
        # situation will discriminate between players.
        situation = (d % n_players) / n_players
        chosen = int(rng.integers(menu))
        scores = rng.random(menu)
        scores /= scores.sum()
        for i in range(menu):
            rows.append(
                {
                    "match_id": f"m{d // 10}",
                    "event_id": f"e{d}",
                    "candidate_index": i,
                    "action_type": ["pass", "carry", "shoot", "retain", "pass", "pass"][
                        i % 6
                    ],
                    "observed": i == chosen,
                    "q_value": float(
                        situation + rng.normal(0, 0.05) + (skill if i == chosen else 0.0)
                    ),
                    "pi_ref": float(scores[i]),
                }
            )
        identity.append(
            {
                "match_id": f"m{d // 10}",
                "event_id": f"e{d}",
                "player_id": player,
                "xt_added": situation,
                "q_value_metric": situation,
                "goals_assists_per_90": situation,
            }
        )
    return pd.DataFrame(rows), pd.DataFrame(identity)


# --------------------------------------------------------------------------- #
# Settings
# --------------------------------------------------------------------------- #


def test_an_unknown_reference_mode_is_refused() -> None:
    with pytest.raises(ValueError, match="unknown reference mode"):
        abl.AblationSetting(name="bad", reference_mode="median")


def test_the_grid_starts_from_the_primary_configuration() -> None:
    """Everything else is read as a deviation from it."""
    first = abl.DEFAULT_GRID[0]
    assert first.name == "baseline"
    assert first.reference_mode == "mean"
    assert first.learned_policy
    assert first.action_types is None


def test_every_setting_carries_a_rationale() -> None:
    """A setting with no stated reason should not be in the grid."""
    for setting in abl.DEFAULT_GRID:
        assert setting.rationale, f"{setting.name} has no rationale"


def test_the_grid_covers_the_axes_section_13_4_names() -> None:
    names = {s.name for s in abl.DEFAULT_GRID}
    assert {"reference_p75", "reference_max"} <= names, "reference-aggregation axis"
    assert "uniform_reference" in names, "reference-source axis"
    assert "menu_pass_only" in names, "action-type axis"


# --------------------------------------------------------------------------- #
# Applying a setting
# --------------------------------------------------------------------------- #


def test_the_baseline_reproduces_a_weighted_mean_reference() -> None:
    scored, _ = _scored(seed=1)
    out = abl.apply_setting(scored, abl.DEFAULT_GRID[0])
    one = out[out["event_id"] == "e0"]
    expected = np.average(one["q_value"], weights=one["pi_ref"])
    assert one["reference_value"].iloc[0] == pytest.approx(expected)
    assert np.allclose(one["dq"], one["q_value"] - expected)


def test_a_max_reference_makes_every_played_action_non_positive() -> None:
    """The proposal's original definition, demonstrated rather than asserted."""
    scored, _ = _scored(seed=2)
    out = abl.apply_setting(
        scored, abl.AblationSetting(name="m", reference_mode="max")
    )
    played = out[out["observed"]]
    assert (played["dq"] <= 0).all()
    assert (played["dq"] < 0).mean() > 0.8


def test_a_uniform_reference_ignores_the_policy_weights() -> None:
    scored, _ = _scored(seed=3)
    out = abl.apply_setting(
        scored, abl.AblationSetting(name="u", learned_policy=False)
    )
    one = out[out["event_id"] == "e0"]
    assert one["reference_value"].iloc[0] == pytest.approx(one["q_value"].mean())


def test_menu_filtering_restricts_the_action_types() -> None:
    scored, _ = _scored(seed=4)
    out = abl.apply_setting(
        scored, abl.AblationSetting(name="p", action_types=("pass",))
    )
    assert set(out["action_type"]) == {"pass"}


def test_a_decision_whose_played_action_is_filtered_out_is_dropped() -> None:
    """Scoring a shot against a pass-only menu would compare two different
    things, so the decision leaves the analysis entirely."""
    scored, _ = _scored(seed=5)
    shot_decisions = set(
        scored.loc[scored["observed"] & (scored["action_type"] == "shoot"), "event_id"]
    )
    assert shot_decisions, "fixture produced no observed shots"
    out = abl.apply_setting(
        scored, abl.AblationSetting(name="p", action_types=("pass",))
    )
    assert not shot_decisions & set(out["event_id"])


def test_every_surviving_decision_still_has_its_played_action() -> None:
    scored, _ = _scored(seed=6)
    out = abl.apply_setting(
        scored, abl.AblationSetting(name="p", action_types=("pass", "carry"))
    )
    counts = out.groupby("event_id")["observed"].sum()
    assert (counts == 1).all()


def test_filtering_everything_returns_an_empty_frame_not_an_error() -> None:
    scored, _ = _scored(seed=7)
    out = abl.apply_setting(
        scored, abl.AblationSetting(name="none", action_types=("nonexistent",))
    )
    assert out.empty


# --------------------------------------------------------------------------- #
# The situation-not-choice flag
# --------------------------------------------------------------------------- #


def test_a_setting_that_tracks_the_situation_is_flagged() -> None:
    """The pattern Franks et al. warn about: a metric can separate players
    cleanly while separating them by the positions they occupy."""
    result = abl.AblationResult(
        setting=abl.DEFAULT_GRID[0],
        split="test",
        discrimination=meta.DiscriminationResult(
            min_actions=50,
            n_players=40,
            mean_correlation=0.90,
            std_correlation=0.01,
            spearman_brown=0.95,
            shuffled_mean=0.0,
        ),
        independence=[
            meta.IndependenceResult(against="q_value_metric", n_players=40, correlation=-0.91)
        ],
    )
    assert result.measures_situation_not_choice


def test_a_discriminative_and_independent_setting_is_not_flagged() -> None:
    result = abl.AblationResult(
        setting=abl.DEFAULT_GRID[0],
        split="test",
        discrimination=meta.DiscriminationResult(
            min_actions=50,
            n_players=40,
            mean_correlation=0.70,
            std_correlation=0.01,
            spearman_brown=0.82,
            shuffled_mean=0.0,
        ),
        independence=[
            meta.IndependenceResult(against="q_value_metric", n_players=40, correlation=0.10)
        ],
    )
    assert not result.measures_situation_not_choice


def test_a_weakly_discriminating_setting_is_not_flagged_even_if_dependent() -> None:
    """The flag is about a *misleading* success, not about dependence alone."""
    result = abl.AblationResult(
        setting=abl.DEFAULT_GRID[0],
        split="test",
        discrimination=meta.DiscriminationResult(
            min_actions=50,
            n_players=40,
            mean_correlation=0.20,
            std_correlation=0.01,
            spearman_brown=0.33,
            shuffled_mean=0.0,
        ),
        independence=[
            meta.IndependenceResult(against="q_value_metric", n_players=40, correlation=-0.90)
        ],
    )
    assert not result.measures_situation_not_choice


def test_a_setting_with_no_independence_data_is_not_flagged() -> None:
    result = abl.AblationResult(setting=abl.DEFAULT_GRID[0], split="test")
    assert not result.measures_situation_not_choice


# --------------------------------------------------------------------------- #
# Running the grid
# --------------------------------------------------------------------------- #


def test_the_grid_runs_every_setting() -> None:
    scored, identity = _scored(n_decisions=400, n_players=8, seed=8)
    results = abl.run_grid(scored, identity, split="test", min_actions=10, repeats=3)
    assert [r.setting.name for r in results] == [s.name for s in abl.DEFAULT_GRID]


def test_the_max_reference_bias_is_quantified_against_the_baseline() -> None:
    scored, identity = _scored(n_decisions=400, n_players=8, seed=9)
    results = abl.run_grid(scored, identity, split="test", min_actions=10, repeats=3)
    bias = abl.max_reference_bias(results)
    assert bias["available"]
    assert bias["max_reference_fraction_positive"] < bias["mean_reference_fraction_positive"]
    assert bias["max_reference_fraction_positive"] == pytest.approx(0.0, abs=1e-6)


def test_the_bias_summary_reports_unavailable_when_settings_are_missing() -> None:
    assert abl.max_reference_bias([])["available"] is False


def test_a_result_is_serialisable() -> None:
    scored, identity = _scored(n_decisions=300, n_players=6, seed=10)
    result = abl.run_setting(
        scored, identity, abl.DEFAULT_GRID[0], split="test", min_actions=10, repeats=3
    )
    d = result.as_dict()
    assert d["setting"]["name"] == "baseline"
    assert "measures_situation_not_choice" in d
    assert "independence" in d


def test_an_empty_input_is_reported_not_crashed() -> None:
    empty = pd.DataFrame(
        columns=[
            "match_id",
            "event_id",
            "candidate_index",
            "action_type",
            "observed",
            "q_value",
            "pi_ref",
        ]
    )
    result = abl.run_setting(
        empty, pd.DataFrame(columns=["match_id", "event_id", "player_id"]),
        abl.DEFAULT_GRID[0], split="test",
    )
    assert result.n_decisions == 0
    assert result.notes
