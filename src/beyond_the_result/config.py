"""Central configuration: filesystem layout and environment-driven settings.

Every module and script resolves paths through this file. Nothing else should
hard-code a directory name, so the layout can change in one place.

Settings come from environment variables, optionally loaded from a local `.env`
(see `.env.example`). All of them have sensible defaults, so the project runs
with no `.env` at all.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: the project works without python-dotenv installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


# --------------------------------------------------------------------------- #
# Filesystem layout
# --------------------------------------------------------------------------- #

#: Repository root — three levels up from src/beyond_the_result/config.py
PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _env_path(var: str, default: Path) -> Path:
    """Read a path from the environment, falling back to a project-relative default."""
    raw = os.getenv(var)
    return Path(raw).expanduser().resolve() if raw else default


@dataclass(frozen=True)
class Paths:
    """Canonical project directories.

    `raw` and `external` are READ-ONLY: never write into them. Derived data goes
    to `interim` (intermediate) or `processed` (analysis-ready Parquet).
    """

    root: Path = PROJECT_ROOT
    data: Path = field(default_factory=lambda: _env_path("BTR_DATA_DIR", PROJECT_ROOT / "data"))

    @property
    def raw(self) -> Path:
        """Immutable first-party downloads (StatsBomb)."""
        return self.data / "raw"

    @property
    def external(self) -> Path:
        """Immutable third-party datasets (DFL, Wyscout, Impect, SkillCorner, Metrica)."""
        return self.data / "external"

    @property
    def interim(self) -> Path:
        """Intermediate artefacts — safe to delete and regenerate."""
        return self.data / "interim"

    @property
    def processed(self) -> Path:
        """Analysis-ready Parquet, partitioned by competition-season."""
        return self.data / "processed"

    @property
    def metadata(self) -> Path:
        """Small derived metadata (profiles, inventories) that is cheap to commit."""
        return self.data / "metadata"

    # -- individual datasets ------------------------------------------------ #
    @property
    def statsbomb(self) -> Path:
        return self.raw / "statsbomb"

    @property
    def dfl_idsse(self) -> Path:
        return self.external / "dfl-idsse"

    @property
    def wyscout(self) -> Path:
        return self.external / "wyscout-pappalardo"

    @property
    def impect(self) -> Path:
        return self.external / "impect-opendata"

    @property
    def skillcorner(self) -> Path:
        return self.external / "skillcorner-opendata"

    @property
    def metrica(self) -> Path:
        return self.external / "metrica-sample-data"

    # -- outputs ------------------------------------------------------------ #
    @property
    def reports(self) -> Path:
        return self.root / "reports"

    @property
    def figures(self) -> Path:
        return self.reports / "figures"

    @property
    def models_dir(self) -> Path:
        return _env_path("BTR_MODELS_DIR", self.root / "models")

    def ensure_writable(self) -> None:
        """Create the directories this project writes into. Never touches raw/external."""
        for p in (self.interim, self.processed, self.metadata, self.figures, self.models_dir):
            p.mkdir(parents=True, exist_ok=True)


@dataclass(frozen=True)
class Settings:
    """Runtime settings. See `.env.example` for documentation of each variable."""

    #: Global seed. Every stochastic step must take its seed from here.
    random_seed: int = int(os.getenv("BTR_RANDOM_SEED", "42"))

    #: Worker threads/processes for downloads and dataframe work.
    n_jobs: int = int(os.getenv("BTR_N_JOBS", "8"))

    #: Logging verbosity.
    log_level: str = os.getenv("BTR_LOG_LEVEL", "INFO").upper()

    #: MLflow tracking location. Default is a local directory, no server needed.
    mlflow_tracking_uri: str = os.getenv("MLFLOW_TRACKING_URI", f"file://{PROJECT_ROOT / 'mlruns'}")
    mlflow_experiment: str = os.getenv("MLFLOW_EXPERIMENT_NAME", "beyond-the-result")

    #: Hugging Face token — only needed to pull gated datasets (e.g. SoccerTrack v2).
    hf_token: str | None = os.getenv("HF_TOKEN")

    #: Base URL for the StatsBomb open-data mirror used by the acquisition script.
    statsbomb_base_url: str = os.getenv(
        "BTR_STATSBOMB_BASE_URL",
        "https://raw.githubusercontent.com/statsbomb/open-data/master/data",
    )


paths = Paths()
settings = Settings()

__all__ = ["PROJECT_ROOT", "Paths", "Settings", "paths", "settings"]
