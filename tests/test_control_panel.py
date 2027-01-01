"""Tests for the control panel.

The panel starts real processes, so the part that must not fail is knowing what
is running: a job that looks finished while it runs would allow two jobs to
write the same results, and one that looks alive after a crash would block the
panel for good.
"""

from __future__ import annotations

import re
import time
from pathlib import Path

import pytest

pytest.importorskip("streamlit", reason="requires the `gui` extra")
pytest.importorskip("fcntl", reason="the panel's job lock needs a Unix system")

from streamlit.testing.v1 import AppTest

from beyond_the_result.config import PROJECT_ROOT
from beyond_the_result.gui import jobs
from beyond_the_result.gui import steps as st_steps
from beyond_the_result.gui.runner import write_job
from beyond_the_result.gui.steps import Step, StepState

PAGES = ("home", "run", "match", "results")


def _step(code: str, **kwargs) -> Step:
    return Step("demo", "", "Demo", "", "", ("-c", code), "", **kwargs)


@pytest.fixture
def workspace(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(jobs, "jobs_dir", lambda: tmp_path)
    yield tmp_path
    if jobs.active():
        jobs.stop()


def _wait(status: str, seconds: float = 20) -> jobs.Job:
    end = time.time() + seconds
    while time.time() < end:
        job = jobs.history()[0]
        if job.status == status:
            return job
        time.sleep(0.1)
    raise AssertionError(f"still {job.status}, wanted {status}: {job.log}")


# --- jobs ------------------------------------------------------------------ #


@pytest.mark.parametrize(("code", "status"), [("print('\\x1b[32mhi\\x1b[0m')", "finished"), ("1/0", "failed")])
def test_result_and_log_are_recorded(workspace: Path, code: str, status: str) -> None:
    jobs.start(_step(code))
    job = _wait(status)
    assert ("hi" if status == "finished" else "ZeroDivisionError") in job.log
    assert "\x1b" not in job.log
    assert jobs.active() is None


def test_only_one_job_at_a_time_and_stop_works(workspace: Path) -> None:
    jobs.start(_step("import time; print('up'); time.sleep(60)"))
    _wait("running")
    with pytest.raises(jobs.JobError, match="still running"):
        jobs.start(_step("print('second')"))
    jobs.stop()
    _wait("stopped")
    with pytest.raises(jobs.JobError):
        jobs.stop()


def test_a_job_whose_process_vanished_is_not_shown_as_running(workspace: Path) -> None:
    """After a reboot the file still says running, but nothing holds the lock."""
    (workspace / "lock").touch()
    write_job(
        workspace / "1-demo.json",
        {"key": "demo", "title": "Demo", "status": "running", "started": 1.0, "pid": 1},
    )
    assert jobs.history()[0].status == "interrupted"
    assert jobs.active() is None
    with pytest.raises(jobs.JobError):  # and pid 1 is never signalled
        jobs.stop()


def test_training_curve_reads_both_log_formats() -> None:
    log = (
        "=== vcse ===\n"
        "  epoch   1  loss 0.3  val Brier 0.090000  (1.0s)\n"
        "  epoch   2  loss 0.2  val Brier 0.080000  (1.0s)\n"
        "=== reference policy (pi_ref) ===\n"
        "  epoch   1  train CE 2.1  val CE 2.12117  top-1 0.2819\n"
    )
    assert [(r["model"], r["epoch"], r["error"]) for r in jobs.training_curve(log)] == [
        (1, 1, 0.09), (1, 2, 0.08), (2, 1, 2.12117),
    ]
    assert [r["name"] for r in jobs.training_curve(log)] == [
        "vcse", "vcse", "reference policy (pi_ref)",
    ]


# --- steps ----------------------------------------------------------------- #


def test_every_step_points_at_a_real_script_and_earlier_steps() -> None:
    seen: set[str] = set()
    for step in st_steps.pipeline():
        assert (PROJECT_ROOT / step.command[0]).is_file()
        assert set(step.needs) <= seen, f"{step.key} needs a later step"
        seen.add(step.key)


def test_step_state_follows_the_files(tmp_path: Path) -> None:
    first = _step("", outputs=(tmp_path / "a",))
    second = Step("two", "", "", "", "", (), "", (tmp_path / "b",), ("demo",))
    both = (first, second)
    assert st_steps.state_of(second, both) is StepState.BLOCKED
    assert st_steps.next_step(both) is first
    (tmp_path / "a").touch()
    assert st_steps.state_of(first, both) is StepState.DONE
    assert st_steps.next_step(both) is second


# --- pages ----------------------------------------------------------------- #


def _open(page: str) -> AppTest:
    app = AppTest.from_file(str(PROJECT_ROOT / "app" / "control_panel.py"), default_timeout=60)
    app.run()
    if page != "home":
        app.switch_page(f"views/{page}.py").run()
    return app


@pytest.mark.parametrize("page", PAGES)
def test_pages_open_without_errors(workspace: Path, page: str) -> None:
    app = _open(page)
    assert not app.exception
    assert app.title


@pytest.mark.parametrize("page", PAGES)
def test_pages_survive_an_empty_project(
    workspace: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch, page: str
) -> None:
    """A new user has built nothing; every page must still explain itself."""
    from beyond_the_result import config

    monkeypatch.setattr(config.Paths, "reports", property(lambda _s: tmp_path / "reports"))
    monkeypatch.setattr(config.Paths, "models_dir", property(lambda _s: tmp_path / "models"))
    monkeypatch.setattr(config.Paths, "processed", property(lambda _s: tmp_path / "processed"))
    app = _open(page)
    assert not app.exception
    explained = [e.value for e in (*app.info, *app.warning, *app.caption)]
    assert any(w in t for t in explained for w in ("Not available", "Next:", "trained yet", "Do this first"))


def test_every_match_view_explains_itself(workspace: Path) -> None:
    """Better options, tactical fouls and empty lists must all open cleanly."""
    app = _open("match")
    views = [s for s in app.selectbox if s.label == "Show"]
    if not views:
        pytest.skip("needs the match data and the saved models")
    for name in views[0].options:
        next(s for s in app.selectbox if s.label == "Show").select(name).run()
        assert not app.exception, name


def test_rerunning_a_finished_step_asks_first(
    workspace: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    started: list[str] = []
    monkeypatch.setattr(jobs, "start", lambda step: started.append(step.key))
    monkeypatch.setattr(Step, "is_done", property(lambda _s: True))
    app = _open("run")
    app.button(key="run-digest").click().run()
    assert started == []
    assert app.button(key="run-download").disabled


def test_the_pipeline_never_imports_the_panel() -> None:
    source = PROJECT_ROOT / "src" / "beyond_the_result"
    for file in source.rglob("*.py"):
        if "gui" not in file.relative_to(source).parts:
            assert not re.search(r"beyond_the_result\.gui|import streamlit", file.read_text()), file
