"""Tests for the demonstration GUI.

Two layers are tested separately, which is why the package is split that way:

- :mod:`beyond_the_result.gui.loading` is plain Python and is exercised
  directly, including its behaviour when an artefact is **absent**. That path
  matters most: a dashboard that fabricates a plausible number to fill a gap is
  worse than one that shows the gap, because a reader can no longer tell
  measured from invented.
- The pages are executed headlessly with Streamlit's ``AppTest``, which runs the
  script and captures exceptions. A page that raises renders an error box to a
  visitor, so "it imports" is not the bar — "it runs end to end" is.

The whole module skips without the `gui` extra, since the research pipeline
must stay runnable with Streamlit uninstalled.
"""

from __future__ import annotations

from pathlib import Path

import pytest

streamlit = pytest.importorskip("streamlit", reason="requires the `gui` extra")

from streamlit.testing.v1 import AppTest  # noqa: E402

from beyond_the_result.gui import components as ui  # noqa: E402
from beyond_the_result.gui import loading  # noqa: E402

#: Anchored to the repository root, not the working directory: AppTest
#: resolves a relative path against its own module, not against cwd.
ROOT = Path(__file__).resolve().parent.parent
APP = ROOT / "app"
PAGES = [APP / "Overview.py", *sorted((APP / "pages").glob("*.py"))]

#: Pages need the real reports to render anything. Without them the pages still
#: run — they show "not built" — so these tests are valid either way.
HAS_REPORTS = loading.load_decision_quality().available


# --------------------------------------------------------------------------- #
# The missing-artefact contract
# --------------------------------------------------------------------------- #


def test_an_absent_report_is_reported_absent_not_invented(tmp_path) -> None:
    artefact = loading.Artefact(key="ablations", path=tmp_path / "nope.json")
    assert not artefact.available
    assert artefact.data is None
    message = artefact.missing_message()
    assert "nope.json" in message
    assert "scripts/run_ablations.py" in message, "must name the command that builds it"


def test_a_truncated_report_counts_as_missing(tmp_path) -> None:
    """An interrupted run leaves half a JSON file. That is a missing report, not
    a crash and not a partial dashboard."""
    path = tmp_path / "half.json"
    path.write_text('{"incomplete": ')
    artefact = loading._read_json("ablations", path)
    assert not artefact.available


def test_every_artefact_key_names_a_real_command() -> None:
    for key, command in loading.PRODUCED_BY.items():
        assert command.startswith("uv run python scripts/"), key
        script = ROOT / command.split()[-1]
        assert script.is_file(), f"{key} points at {script}, which does not exist"


def test_split_labels_cover_every_split() -> None:
    assert set(loading.SPLIT_LABELS) == set(loading.SPLITS)


def test_system_status_reports_every_stage_without_running_anything() -> None:
    status = loading.system_status()
    assert status.total == len(status.stages) > 0
    assert 0 <= status.ready <= status.total
    for stage in status.stages:
        assert stage.detail, f"{stage.name} has no detail string"


# --------------------------------------------------------------------------- #
# Palette rules carried into the GUI
# --------------------------------------------------------------------------- #


def test_the_gui_reuses_the_validated_thesis_palette() -> None:
    """Screen and print must not drift into two different blues."""
    from beyond_the_result.viz import palette as pal

    assert ui.SERIES_ORDER == pal.CATEGORICAL


def test_a_scale_past_the_validated_slots_raises() -> None:
    names = [f"series {i}" for i in range(len(ui.SERIES_ORDER) + 1)]
    with pytest.raises(ValueError, match="facet"):
        ui.series_scale(names)


def test_a_scale_within_the_slots_binds_names_in_fixed_order() -> None:
    scale = ui.series_scale(["a", "b"])
    assert scale.range == list(ui.SERIES_ORDER[:2])
    assert scale.domain == ["a", "b"]


def test_the_pitch_refuses_a_menu_without_candidate_geometry() -> None:
    """The scored tables hold model outputs, not targets. Silently drawing
    nothing would hide that the candidate dataset is missing."""
    import pandas as pd

    menu = pd.DataFrame({"q_value": [0.1], "observed": [True]})
    with pytest.raises(KeyError, match="target_x"):
        ui.decision_pitch({"origin_x": 60.0, "origin_y": 40.0, "player_x": [],
                           "player_y": [], "player_teammate": [], "player_actor": [],
                           "player_keeper": []}, menu)


# --------------------------------------------------------------------------- #
# Pages run end to end
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("page", PAGES, ids=lambda p: p.stem)
def test_page_runs_without_raising(page: Path) -> None:
    app = AppTest.from_file(str(page), default_timeout=300).run()
    assert not app.exception, "\n".join(str(e.value) for e in app.exception)


@pytest.mark.skipif(not HAS_REPORTS, reason="needs the pipeline's reports")
def test_the_overview_shows_measured_numbers_not_placeholders() -> None:
    app = AppTest.from_file(str(APP / "Overview.py"), default_timeout=300).run()
    values = {m.label: m.value for m in app.metric}
    assert values, "the overview rendered no metrics"
    assert values["Decisions scored"] not in {"", "—", "0"}
    # Discrimination is the headline, and it is below target. The GUI must show
    # the real value rather than rounding it into something flattering.
    assert values["Discrimination"].startswith("0.2")


@pytest.mark.skipif(not HAS_REPORTS, reason="needs the pipeline's reports")
def test_no_page_claims_an_accuracy_or_f1_score() -> None:
    """AGENTS.md §2.5: 84.8% of passes complete, so accuracy and F1 flatter a
    model that has learned nothing. The GUI must not reintroduce them just
    because a dashboard usually has them."""
    forbidden = ("accuracy:", "f1 score", "f1-score", "confusion matrix")
    for page in PAGES:
        text = page.read_text().lower()
        for term in forbidden:
            # Allowed only where the page explains why it is absent.
            if term in text:
                assert any(
                    marker in text
                    for marker in ("deliberately absent", "never reports", "worthless")
                ), f"{page.name} mentions {term!r} without explaining its absence"


@pytest.mark.skipif(not HAS_REPORTS, reason="needs the pipeline's reports")
def test_the_explorer_surfaces_a_real_decision() -> None:
    app = AppTest.from_file(str(APP / "pages/3_Decision_Explorer.py"), default_timeout=300).run()
    labels = {m.label for m in app.metric}
    assert {"Action played", "Action value Q", "Reference", "DQ"} <= labels


def test_pages_are_thin_wrappers() -> None:
    """Pages assemble; they do not compute. Mirrors the `scripts/` convention —
    a page that fits or scores something has put research logic out of reach of
    the test suite."""
    banned = ("def fit", "def train", ".fit(", "HistGradientBoosting")
    for page in PAGES:
        text = page.read_text()
        for term in banned:
            assert term not in text, f"{page.name} contains modelling code ({term})"
