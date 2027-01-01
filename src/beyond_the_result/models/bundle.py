"""Save, restore and apply the fitted components behind ``DQ``.

`DQ` is arithmetic over fitted parts: a success model per action type, the
reference policy ``pi_ref`` and the xT surface. Until they are persisted, the
only way to score a decision is to refit all of them. One bundle holds
everything :func:`~beyond_the_result.models.decision_quality.decision_quality`
needs, so a match can be scored with *exactly* the models the reports describe.

Three choices matter for the validity of a score produced this way:

1. **The parts are stored together.** Mixing a reference policy from one run
   with success models from another would give a `DQ` that no report describes.
2. **The feature list and menu configuration travel with the weights.** The
   estimators take a bare array, so a reordered feature list would be accepted
   silently and give wrong numbers. Loading refuses instead.
3. **The assumptions travel too** -- the retain policy and turnover model are
   inputs to every ``Q``, not runtime options to be chosen again later.

The file is a pickle, because it holds scikit-learn estimators. **Unpickling
runs code: only load bundles this project wrote.**
"""

from __future__ import annotations

import json
import pickle
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import pandas as pd
import sklearn

from beyond_the_result.config import paths
from beyond_the_result.features.action_menu import ActionType, MenuConfig
from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models.decision_quality import (
    QConfig,
    TurnoverModel,
    action_values,
    decision_quality,
    drop_excluded_candidates,
)
from beyond_the_result.models.selection import ListwiseScorer, SelectionModel
from beyond_the_result.models.success import RetainPolicy, SuccessModel, SuccessSuite
from beyond_the_result.models.xt import ExpectedThreat

#: Bumped whenever the payload layout, or the way menus are built, changes.
#: 2: options that are impossible at a dead ball left the menu.
FORMAT_VERSION = 2

BUNDLE_FILE = "dq_models.pkl"
MANIFEST_FILE = "manifest.json"


class BundleError(RuntimeError):
    """A saved bundle is missing, or cannot be used safely by this code."""


def default_bundle_dir() -> Path:
    """Where the headline models live."""
    return paths.models_dir / "decision_quality"


@dataclass
class DecisionQualityModels:
    """Every fitted part needed to turn candidate rows into ``DQ``."""

    suite: SuccessSuite
    xt: ExpectedThreat
    policy: SelectionModel
    config: QConfig = field(default_factory=QConfig)
    #: How candidate menus must be built for these models.
    menu: MenuConfig = field(default_factory=MenuConfig)
    #: Provenance: seed, creation time, training sizes.
    metadata: dict[str, Any] = field(default_factory=dict)

    def score(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Score every candidate in ``frame``; same columns as the DQ tables.

        Excluded candidates are dropped before either side is computed, so an
        excluded option carries no reference mass.
        """
        frame = drop_excluded_candidates(frame, self.suite)
        values = action_values(frame, self.suite, self.xt, self.config)
        return decision_quality(
            values,
            selection=self.policy.predict(frame),
            mode=self.config.reference_mode,
        )


def _manifest(models: DecisionQualityModels) -> dict[str, Any]:
    """Human-readable description, also stored inside the bundle."""
    return {
        "format_version": FORMAT_VERSION,
        "created_utc": datetime.now(UTC).isoformat(timespec="seconds"),
        "sklearn_version": sklearn.__version__,
        "feature_columns": list(FEATURE_COLUMNS),
        "menu_config": asdict(models.menu),
        "reference_policy": models.policy.name,
        "reference_mode": models.config.reference_mode,
        "turnover": models.config.turnover.as_dict(),
        "retain_policy": models.suite.retain.as_dict(),
        "retention_base_rate": models.suite.retention_base_rate,
        "training_rows": {k: m.n_train for k, m in models.suite.models.items()},
        "training_decisions": models.policy.n_train_decisions,
        **models.metadata,
    }


def save_models(models: DecisionQualityModels, directory: Path | None = None) -> Path:
    """Write the bundle and its manifest. Returns the bundle path."""
    out = directory or default_bundle_dir()
    out.mkdir(parents=True, exist_ok=True)
    scorer = models.policy.estimator
    listwise = isinstance(scorer, ListwiseScorer)
    manifest = _manifest(models)
    payload = {
        "manifest": manifest,
        # Plain values rather than our own class instances, so renaming a class
        # does not make an existing bundle unreadable.
        "success": {
            name: {
                "estimator": m.estimator,
                "base_rate": m.base_rate,
                "n_train": m.n_train,
            }
            for name, m in models.suite.models.items()
        },
        "retain": asdict(models.suite.retain),
        "retention_base_rate": models.suite.retention_base_rate,
        "xt": {"n_x": models.xt.n_x, "n_y": models.xt.n_y, "value": models.xt.value_grid()},
        "policy": {
            "name": models.policy.name,
            "listwise": listwise,
            "n_train_decisions": models.policy.n_train_decisions,
            "estimator": scorer.state() if listwise else scorer,
        },
        "turnover": asdict(models.config.turnover),
        "reference_mode": models.config.reference_mode,
        "menu": asdict(models.menu),
        "metadata": models.metadata,
    }
    destination = out / BUNDLE_FILE
    # Replace in one step: an interrupted save must not destroy a good bundle.
    temporary = destination.with_suffix(".tmp")
    with temporary.open("wb") as fh:
        pickle.dump(payload, fh)
    temporary.replace(destination)
    (out / MANIFEST_FILE).write_text(json.dumps(manifest, indent=2) + "\n")
    return destination


def load_models(
    directory: Path | None = None, *, device: str = "cpu"
) -> DecisionQualityModels:
    """Restore a bundle written by :func:`save_models`.

    CPU by default: one match is a few tens of thousands of rows.

    Raises:
        BundleError: when the bundle is absent, or was written for a different
            feature set, layout or scikit-learn version. Each would otherwise
            risk plausible-looking wrong scores.
    """
    path = (directory or default_bundle_dir()) / BUNDLE_FILE
    if not path.is_file():
        raise BundleError(
            f"no saved models at {path}. "
            "Run: uv run python scripts/build_decision_quality.py --fit-only"
        )
    with path.open("rb") as fh:
        payload = pickle.load(fh)

    manifest = payload["manifest"]
    refit = "Refit with scripts/build_decision_quality.py --fit-only."
    if manifest["format_version"] != FORMAT_VERSION:
        raise BundleError(
            f"{path} has format {manifest['format_version']}, expected {FORMAT_VERSION}. {refit}"
        )
    if manifest["feature_columns"] != list(FEATURE_COLUMNS):
        raise BundleError(f"{path} was fitted on a different feature list. {refit}")
    if manifest["sklearn_version"] != sklearn.__version__:
        raise BundleError(
            f"{path} was written by scikit-learn {manifest['sklearn_version']}, "
            f"this is {sklearn.__version__}. {refit}"
        )

    suite = SuccessSuite(
        models={
            name: SuccessModel(action_type=ActionType(name), **state)
            for name, state in payload["success"].items()
        },
        retain=RetainPolicy(**payload["retain"]),
        retention_base_rate=payload["retention_base_rate"],
    )
    stored = payload["policy"]
    policy = SelectionModel(
        name=stored["name"],
        listwise=stored["listwise"],
        n_train_decisions=stored["n_train_decisions"],
        estimator=ListwiseScorer.from_state(stored["estimator"], device=device)
        if stored["listwise"]
        else stored["estimator"],
    )
    return DecisionQualityModels(
        suite=suite,
        xt=ExpectedThreat(**payload["xt"]),
        policy=policy,
        config=QConfig(
            turnover=TurnoverModel(**payload["turnover"]),
            reference_mode=payload["reference_mode"],
        ),
        menu=MenuConfig(**payload["menu"]),
        metadata=payload["metadata"],
    )
