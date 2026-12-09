"""Registry of the datasets this project uses.

One place that answers: what datasets exist, where they live, what shape they are
in, and whether they can support the counterfactual action menu. Adding a new
football dataset means adding one `DatasetSpec` here plus a loader module — no
restructuring elsewhere.

Nothing here reads data. It describes it.
"""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path

from beyond_the_result.config import paths


class Role(StrEnum):
    """What a dataset is used for. Drives nothing automatically; it documents intent."""

    PRIMARY = "primary"  # trains and tests the core model
    BENCHMARK = "benchmark"  # measures a limitation of the primary corpus
    CROSS_PROVIDER = "cross_provider"  # robustness across annotation conventions
    EXTERNAL_VALIDITY = "external_validity"  # do component models transfer?
    SUPPLEMENTARY = "supplementary"  # development, visualisation, sanity checks


class Positions(StrEnum):
    """Whether a dataset reveals where the other players were standing.

    This is the binding requirement for the project: the feasible action set
    cannot be constructed without it. Most open football data fails it.
    """

    FULL = "full"  # every player, continuously tracked
    PARTIAL = "partial"  # only players inside the camera's visible area
    AGGREGATE = "aggregate"  # counts or bands, not coordinates
    NONE = "none"  # event location only


@dataclass(frozen=True)
class DatasetSpec:
    """Static description of one dataset. See docs/datasets/ for the long form."""

    slug: str
    name: str
    role: Role
    positions: Positions
    licence: str
    source_url: str
    formats: tuple[str, ...]
    #: Resolved at access time so BTR_DATA_DIR relocation keeps working.
    path_factory: object = field(repr=False, default=None)
    #: True when scripts/download_data.py can fetch it unattended.
    scripted_download: bool = False
    notes: str = ""

    @property
    def path(self) -> Path:
        if self.path_factory is None:  # pragma: no cover - every spec sets one
            raise ValueError(f"{self.slug} has no path_factory")
        return self.path_factory()  # type: ignore[operator]

    @property
    def is_available(self) -> bool:
        """True when the dataset directory exists and is not empty."""
        p = self.path
        return p.is_dir() and any(p.iterdir())

    def size_bytes(self) -> int:
        """Total size on disk. Returns 0 when absent."""
        if not self.path.is_dir():
            return 0
        return sum(f.stat().st_size for f in self.path.rglob("*") if f.is_file())


REGISTRY: dict[str, DatasetSpec] = {
    "statsbomb": DatasetSpec(
        slug="statsbomb",
        name="StatsBomb Open Data (360 subset)",
        role=Role.PRIMARY,
        positions=Positions.PARTIAL,
        licence="StatsBomb Open Data Licence - attribution and logo required",
        source_url="https://github.com/statsbomb/open-data",
        formats=("JSON",),
        path_factory=lambda: paths.statsbomb,
        scripted_download=True,
        notes="Only source with opponent positions at sufficient scale. Freeze frames "
        "see a mean of 8.0 of 11 opponents.",
    ),
    "dfl-idsse": DatasetSpec(
        slug="dfl-idsse",
        name="DFL / IDSSE integrated tracking + events",
        role=Role.BENCHMARK,
        positions=Positions.FULL,
        licence="CC-BY 4.0",
        source_url="https://huggingface.co/datasets/pysport/idsse-data",
        formats=("XML",),
        path_factory=lambda: paths.dfl_idsse,
        notes="7 matches at 25 Hz. Too small to train on; used to measure what partial "
        "observability costs.",
    ),
    "wyscout-pappalardo": DatasetSpec(
        slug="wyscout-pappalardo",
        name="Wyscout public event dataset (Pappalardo et al., 2019)",
        role=Role.EXTERNAL_VALIDITY,
        positions=Positions.NONE,
        licence="CC-BY 4.0",
        source_url="https://doi.org/10.6084/m9.figshare.c.4415000",
        formats=("JSON", "CSV"),
        path_factory=lambda: paths.wyscout,
        notes="Largest open event corpus, but no positional context - cannot build an action menu.",
    ),
    "impect-opendata": DatasetSpec(
        slug="impect-opendata",
        name="Impect Open Data (Bundesliga 2023/24)",
        role=Role.CROSS_PROVIDER,
        positions=Positions.AGGREGATE,
        licence="Custom - credit Impect and display their logo",
        source_url="https://github.com/ImpectAPI/open-data",
        formats=("JSON", "PDF"),
        path_factory=lambda: paths.impect,
        notes="'opponents' is a packing count, not coordinates. Used for cross-provider "
        "checks and the third-party pxT metric.",
    ),
    "skillcorner-opendata": DatasetSpec(
        slug="skillcorner-opendata",
        name="SkillCorner Open Data",
        role=Role.SUPPLEMENTARY,
        positions=Positions.PARTIAL,
        licence="MIT",
        source_url="https://github.com/SkillCorner/opendata",
        formats=("JSON",),
        path_factory=lambda: paths.skillcorner,
        notes="20 A-League matches of broadcast tracking, plus 3D body pose for two.",
    ),
    "metrica-sample-data": DatasetSpec(
        slug="metrica-sample-data",
        name="Metrica Sports sample data",
        role=Role.SUPPLEMENTARY,
        positions=Positions.FULL,
        licence="No formal licence - acknowledge source, do not redistribute",
        source_url="https://github.com/metrica-sports/sample-data",
        formats=("CSV", "JSON", "XML"),
        path_factory=lambda: paths.metrica,
        notes="3 anonymised matches. Pipeline development and visualisation only.",
    ),
}


def get(slug: str) -> DatasetSpec:
    """Look up one dataset, with a helpful error listing valid slugs."""
    try:
        return REGISTRY[slug]
    except KeyError:
        raise KeyError(f"unknown dataset {slug!r}; known: {', '.join(sorted(REGISTRY))}") from None


def iter_specs() -> Iterator[DatasetSpec]:
    """Every registered dataset, primary first then by slug."""
    yield from sorted(REGISTRY.values(), key=lambda s: (s.role is not Role.PRIMARY, s.slug))


def availability() -> list[dict[str, object]]:
    """Snapshot of which datasets are present on this machine.

    Used by the CLI and by tests; safe to call when nothing is downloaded.
    """
    return [
        {
            "slug": s.slug,
            "name": s.name,
            "role": s.role.value,
            "positions": s.positions.value,
            "available": s.is_available,
            "size_bytes": s.size_bytes(),
            "path": str(s.path),
        }
        for s in iter_specs()
    ]
