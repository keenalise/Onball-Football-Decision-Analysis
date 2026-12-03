"""Smoke tests for the project layout and configuration.

These are deliberately cheap and require no datasets, so they can run in CI.
Tests needing the ~15 GB corpus must be marked `needs_data`.
"""

from __future__ import annotations

from pathlib import Path

from beyond_the_result import __version__
from beyond_the_result.config import PROJECT_ROOT, paths, settings


def test_version_is_set() -> None:
    assert __version__


def test_project_root_is_the_repository() -> None:
    assert (PROJECT_ROOT / "pyproject.toml").is_file()
    assert (PROJECT_ROOT / "src" / "beyond_the_result").is_dir()


def test_expected_directories_exist() -> None:
    for p in (paths.data, paths.raw, paths.external, paths.processed, paths.interim):
        assert p.is_dir(), f"missing directory: {p}"


def test_dataset_paths_are_under_the_data_root() -> None:
    for p in (paths.statsbomb, paths.dfl_idsse, paths.wyscout, paths.impect):
        assert paths.data in p.parents


def test_ensure_writable_never_touches_immutable_dirs(tmp_path: Path) -> None:
    """raw/ and external/ are read-only by contract; ensure_writable must not create them."""
    from beyond_the_result.config import Paths

    p = Paths(data=tmp_path / "data")
    p.ensure_writable()
    assert p.processed.is_dir() and p.interim.is_dir()
    assert not p.raw.exists(), "ensure_writable() must not create the immutable raw/ dir"
    assert not p.external.exists()


def test_settings_defaults_are_sane() -> None:
    assert settings.random_seed >= 0
    assert settings.n_jobs >= 1
    assert settings.log_level in {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}
    assert settings.statsbomb_base_url.startswith("https://")


def test_env_example_documents_every_setting() -> None:
    """Guard against a setting being added to config.py but not documented."""
    env_example = (PROJECT_ROOT / ".env.example").read_text()
    for var in (
        "BTR_DATA_DIR",
        "BTR_RANDOM_SEED",
        "BTR_N_JOBS",
        "BTR_LOG_LEVEL",
        "MLFLOW_TRACKING_URI",
        "BTR_STATSBOMB_BASE_URL",
        "HF_TOKEN",
    ):
        assert var in env_example, f"{var} is not documented in .env.example"
