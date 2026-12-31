"""Tests for the stratified error analysis (CONTEXT.md §13.5).

The headline concern is the failure mode §13.5 names explicitly, because this
project's own earlier prototype exhibited it: **defenders and goalkeepers
scoring highest because safe play is low-variance**. A metric that ranks
centre-backs above playmakers is measuring risk aversion while looking entirely
reasonable in aggregate, so the detector has to work in both directions -- it
must fire when the artefact is present and stay quiet when it is not.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from beyond_the_result.evaluation import error_analysis as err
from beyond_the_result.features import geometry as geo


def _frame(
    defensive_bonus: float = 0.0, n: int = 400, seed: int = 0, noise: float = 0.01
) -> pd.DataFrame:
    """Played actions with a tunable positional advantage built in."""
    rng = np.random.default_rng(seed)
    groups = ["goalkeeper", "defender", "midfielder", "forward"]
    positions = {
        "goalkeeper": "Goalkeeper",
        "defender": "Center Back",
        "midfielder": "Center Midfield",
        "forward": "Center Forward",
    }
    rows = []
    for group in groups:
        bonus = defensive_bonus if group in ("goalkeeper", "defender") else 0.0
        for _ in range(n):
            rows.append(
                {
                    "position": positions[group],
                    "dq": float(rng.normal(bonus, noise)),
                    "origin_x": float(rng.uniform(0, geo.PITCH_LENGTH)),
                    "n_visible_opponents": int(rng.integers(0, 12)),
                    "action_type": "pass",
                }
            )
    return pd.DataFrame(rows)


# --------------------------------------------------------------------------- #
# Grouping helpers
# --------------------------------------------------------------------------- #


def test_positions_collapse_to_broad_groups() -> None:
    assert err.position_group("Goalkeeper") == "goalkeeper"
    assert err.position_group("Left Center Back") == "defender"
    assert err.position_group("Defensive Midfield") == "midfielder"
    assert err.position_group("Right Wing") == "forward"


def test_an_unknown_position_becomes_other_not_a_guess() -> None:
    assert err.position_group("Sweeper Keeper Deluxe") == "other"
    assert err.position_group("") == "other"


def test_position_groups_do_not_overlap() -> None:
    """A position in two groups would be double-counted in the bias test."""
    seen: set[str] = set()
    for members in err.POSITION_GROUPS.values():
        assert not seen & set(members)
        seen |= set(members)


def test_pitch_thirds_partition_the_pitch() -> None:
    assert err.pitch_third(0.0) == "own"
    assert err.pitch_third(geo.PITCH_LENGTH / 2) == "middle"
    assert err.pitch_third(geo.PITCH_LENGTH) == "final"
    assert {err.pitch_third(float(x)) for x in range(121)} == {"own", "middle", "final"}


# --------------------------------------------------------------------------- #
# Stratification
# --------------------------------------------------------------------------- #


def test_stratify_reports_mean_and_standard_error() -> None:
    frame = err.prepare(_frame(seed=1))
    strata = frame.pipe(err.stratify, "position_group")
    assert {s.value for s in strata} == {
        "goalkeeper",
        "defender",
        "midfielder",
        "forward",
    }
    for s in strata:
        assert s.n == 400
        assert s.standard_error == pytest.approx(s.std / np.sqrt(s.n))


def test_thin_strata_are_dropped_rather_than_reported() -> None:
    """A mean over a handful of actions is noise wearing a number's clothes."""
    frame = err.prepare(_frame(n=20, seed=2))
    assert err.stratify(frame, "position_group", min_rows=100) == []


def test_stratifying_on_a_missing_column_raises() -> None:
    with pytest.raises(KeyError):
        err.stratify(_frame(), "not_a_column")


def test_non_finite_values_are_excluded_from_a_stratum() -> None:
    frame = err.prepare(_frame(seed=3))
    frame.loc[frame.index[:50], "dq"] = np.nan
    strata = err.stratify(frame, "position_group", min_rows=10)
    total = sum(s.n for s in strata)
    assert total == len(frame) - 50


def test_prepare_adds_the_derived_columns() -> None:
    prepared = err.prepare(_frame(seed=4))
    assert {"position_group", "pitch_third", "visibility_band"} <= set(prepared.columns)


def test_prepare_leaves_the_input_untouched() -> None:
    frame = _frame(seed=5)
    before = list(frame.columns)
    err.prepare(frame)
    assert list(frame.columns) == before


# --------------------------------------------------------------------------- #
# The positional failure mode
# --------------------------------------------------------------------------- #


def test_the_failure_mode_is_detected_when_present() -> None:
    """Defenders and keepers scoring highest is the prototype's known artefact."""
    frame = err.prepare(_frame(defensive_bonus=0.02, seed=6))
    result = err.position_bias(frame)
    assert result.defensive_advantage > 0
    assert result.failure_mode_present
    assert result.ranking[0] in ("goalkeeper", "defender")


def test_the_failure_mode_is_not_reported_when_absent() -> None:
    """A detector that always fires would be useless."""
    frame = err.prepare(_frame(defensive_bonus=0.0, seed=7))
    result = err.position_bias(frame)
    assert not result.failure_mode_present


def test_the_gap_is_expressed_in_standard_errors() -> None:
    """So that "clearly higher" has a definition rather than being eyeballed."""
    tight = err.position_bias(err.prepare(_frame(defensive_bonus=0.02, noise=0.005, seed=8)))
    loose = err.position_bias(err.prepare(_frame(defensive_bonus=0.02, noise=0.10, seed=8)))
    assert tight.advantage_in_standard_errors > loose.advantage_in_standard_errors


def test_missing_position_groups_give_nan_rather_than_a_false_negative() -> None:
    """With only defenders present the comparison is undefined, not 'passed'."""
    frame = err.prepare(_frame(seed=9))
    frame = frame[frame["position_group"].isin(["defender", "goalkeeper"])]
    result = err.position_bias(frame)
    assert np.isnan(result.defensive_advantage)
    assert not result.failure_mode_present


def test_the_verdict_states_the_failure_mode_plainly() -> None:
    report = err.analyse(_frame(defensive_bonus=0.02, seed=10), split="test")
    assert "FAILURE MODE PRESENT" in report.verdict()
    assert "risk aversion" in report.verdict()


def test_the_verdict_says_so_when_the_mode_is_absent() -> None:
    report = err.analyse(_frame(defensive_bonus=0.0, seed=11), split="test")
    assert "not detected" in report.verdict()


# --------------------------------------------------------------------------- #
# Role normalisation -- the correction, and what it costs
# --------------------------------------------------------------------------- #


def test_role_normalisation_removes_the_positional_gap() -> None:
    frame = err.prepare(_frame(defensive_bonus=0.02, seed=12))
    frame["dq_normalised"] = err.role_normalise(frame)
    result = err.position_bias(frame, value_column="dq_normalised")
    assert not result.failure_mode_present
    assert abs(result.defensive_advantage) < 1e-9


def test_role_normalisation_centres_every_group_on_zero() -> None:
    frame = err.prepare(_frame(defensive_bonus=0.03, seed=13))
    normalised = err.role_normalise(frame)
    means = normalised.groupby(frame["position_group"]).mean()
    assert np.allclose(means.to_numpy(), 0.0, atol=1e-9)


def test_role_normalisation_also_erases_a_genuine_difference() -> None:
    """The cost of the correction, asserted so it cannot be forgotten: a real
    positional difference in decision quality is removed along with the
    artefact, which is why the raw metric stays primary."""
    frame = err.prepare(_frame(defensive_bonus=0.02, seed=14))
    raw_gap = err.position_bias(frame).defensive_advantage
    frame["dq_normalised"] = err.role_normalise(frame)
    normalised_gap = err.position_bias(
        frame, value_column="dq_normalised"
    ).defensive_advantage
    assert raw_gap > 0.01
    assert abs(normalised_gap) < 1e-9


# --------------------------------------------------------------------------- #
# The report
# --------------------------------------------------------------------------- #


def test_the_report_covers_every_available_dimension() -> None:
    report = err.analyse(_frame(seed=15), split="validation")
    assert {"position_group", "pitch_third", "visibility_band", "action_type"} <= set(
        report.by_dimension
    )


def test_unavailable_dimensions_are_noted_not_silently_skipped() -> None:
    frame = _frame(seed=16).drop(columns=["n_visible_opponents"])
    report = err.analyse(frame, split="validation")
    assert any("visibility_band" in note for note in report.notes)


def test_the_report_is_serialisable() -> None:
    d = err.analyse(_frame(defensive_bonus=0.02, seed=17), split="test").as_dict()
    assert d["split"] == "test"
    assert d["position_bias"]["failure_mode_present"] is True
    assert "position_group" in d["by_dimension"]
