"""Demonstrating the leakage this project's split design prevents (§13.4).

CONTEXT.md §13.4 asks for "temporal vs random split (reported to *demonstrate*
the leakage effect)". The point is not to find a better split — the
chronological, match-level split is already fixed and defended in §10 — but to
put a number on what the discipline buys, so that "we avoided leakage" stops
being a claim and becomes a measurement.

Three split designs are compared, fitting the identical model on each:

======================= ====================================================
``chronological_match`` The project's design: split by match, test strictly
                        later in time. The honest number.
``random_match``        Split by match, but at random across the whole
                        corpus. Removes the temporal boundary, so the model
                        trains on matches from the same competition-season it
                        is tested on.
``random_action``       Split individual actions at random, ignoring matches
                        entirely. The forbidden design (AGENTS.md §2.4):
                        actions from the same match — often the same
                        possession — land on both sides.
======================= ====================================================

**The results of the latter two are not results.** They are measurements of an
error, produced by deliberately pooling evaluation data into training. They must
never be quoted as model performance, and `LeakageResult.is_honest` marks which
is which so a reader cannot mistake one for the other.

**This three-way comparison turned out to be confounded, and is retained as a
negative methodological result.** Measured, the leaky designs scored *worse*
than the honest one (random_match 0.08883, random_action 0.08822, chronological
0.08707 `[MEASURED]`). The designs differ in three ways simultaneously -- which
rows are tested, how many rows are trained on, and whether leakage is present --
so no difference between them is attributable to leakage. The chronological
design tested on a smaller, apparently easier held-out set while training on
roughly 10% more rows, and those effects dominate.

:func:`controlled_contamination_split` is the corrected design: it holds the
test rows **identical** across conditions and matches the training-set size, so
the only thing that varies is whether the model saw other actions from the same
matches. Use that for any claim about leakage; the three-way comparison above
only demonstrates that a naive split comparison cannot support one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import pandas as pd

from beyond_the_result.config import settings
from beyond_the_result.evaluation.metrics import ProbabilisticReport, evaluate_probabilistic
from beyond_the_result.features.extraction import FEATURE_COLUMNS

#: Features derived from the 360 freeze frame. The "freeze-frame features
#: on/off" axis of §13.4 removes exactly these.
FREEZE_FRAME_COLUMNS: tuple[str, ...] = (
    "opponents_in_lane",
    "nearest_opponent_at_origin",
    "nearest_opponent_at_target",
    "opponents_closer_to_goal_than_target",
    "has_frame",
    "n_visible_opponents",
    "n_visible_teammates",
    "target_visible",
)

#: What remains without them: event-derived geometry and match context.
EVENT_ONLY_COLUMNS: tuple[str, ...] = tuple(
    c for c in FEATURE_COLUMNS if c not in FREEZE_FRAME_COLUMNS
)

SPLIT_DESIGNS: tuple[str, ...] = ("chronological_match", "random_match", "random_action")

#: Designs whose numbers are measurements of an error, not of a model.
LEAKY_DESIGNS: frozenset[str] = frozenset({"random_match", "random_action"})


@dataclass
class LeakageResult:
    """One split design's measured performance."""

    design: str
    feature_set: str
    n_train: int
    n_test: int
    report: ProbabilisticReport
    notes: list[str] = field(default_factory=list)

    @property
    def is_honest(self) -> bool:
        """False when the number was produced by a deliberately leaky design."""
        return self.design not in LEAKY_DESIGNS

    def as_dict(self) -> dict[str, Any]:
        return {
            "design": self.design,
            "feature_set": self.feature_set,
            "is_honest": self.is_honest,
            "n_train": self.n_train,
            "n_test": self.n_test,
            "brier": round(self.report.brier, 6),
            "log_loss": round(self.report.log_loss, 6),
            "roc_auc": (
                None if self.report.roc_auc is None else round(self.report.roc_auc, 6)
            ),
            "ece": round(self.report.ece, 6),
            "warning": (
                None
                if self.is_honest
                else "NOT a performance result: produced by a deliberately leaky split"
            ),
            "notes": self.notes,
        }


def make_split(
    frame: pd.DataFrame,
    design: str,
    *,
    test_fraction: float = 0.25,
    seed: int = 42,
    chronological_test_matches: set[str] | None = None,
) -> tuple[np.ndarray, np.ndarray]:
    """Boolean train/test masks for one split design.

    Args:
        frame: Pooled rows carrying ``match_id``.
        design: One of :data:`SPLIT_DESIGNS`.
        test_fraction: Share held out, for the random designs.
        seed: Reproducibility.
        chronological_test_matches: The real held-out matches, required by the
            ``chronological_match`` design so it reproduces the project's own
            boundary rather than inventing a new one.
    """
    if design not in SPLIT_DESIGNS:
        raise ValueError(f"unknown split design {design!r}; choose from {SPLIT_DESIGNS}")

    matches = frame["match_id"].to_numpy()
    if design == "chronological_match":
        if not chronological_test_matches:
            raise ValueError(
                "chronological_match needs the project's actual held-out matches; "
                "re-deriving a time boundary here would not reproduce §10"
            )
        test = np.isin(matches, list(chronological_test_matches))
        return ~test, test

    rng = np.random.default_rng(seed)
    if design == "random_match":
        unique = np.unique(matches)
        rng.shuffle(unique)
        n_test = max(1, round(len(unique) * test_fraction))
        test = np.isin(matches, unique[:n_test])
        return ~test, test

    # random_action: the forbidden design. Actions from one match, often one
    # possession, land on both sides.
    test = rng.random(len(frame)) < test_fraction
    return ~test, test


def fit_and_score(
    frame: pd.DataFrame,
    train_mask: np.ndarray,
    test_mask: np.ndarray,
    *,
    design: str,
    feature_set: str,
    columns: tuple[str, ...],
    seed: int = settings.random_seed,
) -> LeakageResult:
    """Fit a gradient-boosted success model on one split and score it."""
    from sklearn.ensemble import HistGradientBoostingClassifier

    x = frame[list(columns)].to_numpy(dtype=np.float32)
    y = frame["success"].to_numpy(dtype=int)
    x_train, y_train = x[train_mask], y[train_mask]
    x_test, y_test = x[test_mask], y[test_mask]

    estimator = HistGradientBoostingClassifier(
        max_iter=300,
        learning_rate=0.1,
        max_leaf_nodes=31,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=seed,
    )
    estimator.fit(x_train, y_train)
    probabilities = estimator.predict_proba(x_test)[:, 1]

    return LeakageResult(
        design=design,
        feature_set=feature_set,
        n_train=int(train_mask.sum()),
        n_test=int(test_mask.sum()),
        report=evaluate_probabilistic(
            f"{design}/{feature_set}",
            y_test,
            probabilities,
            baseline_rate=float(y_train.mean()),
        ),
    )


def leakage_summary(results: list[LeakageResult]) -> dict[str, Any]:
    """Quantify what the split discipline costs in apparent performance.

    A *negative* "inflation" would mean the leaky design scored worse, which
    would undermine the split design's justification and must be reported as
    such rather than hidden.
    """
    honest = [r for r in results if r.design == "chronological_match"]
    if not honest:
        return {"available": False}
    reference = honest[0].report.brier
    out: dict[str, Any] = {
        "available": True,
        "chronological_brier": round(reference, 6),
        "designs": {},
    }
    for result in results:
        if result.design == "chronological_match":
            continue
        out["designs"][result.design] = {
            "brier": round(result.report.brier, 6),
            "apparent_improvement": round(reference - result.report.brier, 6),
            "relative_improvement": round(
                (reference - result.report.brier) / reference, 6
            )
            if reference > 0
            else None,
        }
    return out


def feature_set_summary(results: list[LeakageResult]) -> dict[str, Any]:
    """What the 360 freeze-frame features are worth, on an honest split.

    This is §13.4's "freeze-frame features on/off" axis. It matters beyond
    curiosity: if the freeze-frame features add little, the project's entire
    reliance on the one dataset that has them is weakened.
    """
    honest = {r.feature_set: r for r in results if r.is_honest}
    if not {"all", "event_only"} <= set(honest):
        return {"available": False}
    with_frames = honest["all"].report
    without = honest["event_only"].report
    return {
        "available": True,
        "brier_with_freeze_frame": round(with_frames.brier, 6),
        "brier_event_only": round(without.brier, 6),
        "brier_improvement": round(without.brier - with_frames.brier, 6),
        "auc_with_freeze_frame": (
            None if with_frames.roc_auc is None else round(with_frames.roc_auc, 6)
        ),
        "auc_event_only": (
            None if without.roc_auc is None else round(without.roc_auc, 6)
        ),
        "n_freeze_frame_features": len(FREEZE_FRAME_COLUMNS),
    }


# --------------------------------------------------------------------------- #
# Controlled contamination
# --------------------------------------------------------------------------- #
#
# The three-design comparison above turned out to be **confounded**, and the
# measurement said so: the leaky designs scored *worse* than the honest one
# (random_match 0.08883, random_action 0.08822, chronological 0.08707
# `[MEASURED]`). The reason is that the designs differ in three ways at once --
# which rows are tested, how many rows are trained on, and whether leakage is
# present -- so the comparison cannot attribute a difference to any of them. The
# chronological design happened to test on a larger-and-easier held-out set
# while training on 10% more rows.
#
# This function fixes the design. The test rows are held **identical** across
# conditions and the training-set size is matched, so the only thing that varies
# is whether the model has seen *other actions from the same matches*.

CONTAMINATION_CONDITIONS: tuple[str, ...] = ("clean", "contaminated")


def controlled_contamination_split(
    frame: pd.DataFrame,
    *,
    held_out_matches: set[str],
    condition: str,
    test_fraction_of_held_out: float = 0.5,
    seed: int = 42,
) -> tuple[np.ndarray, np.ndarray]:
    """Train/test masks that isolate same-match contamination.

    The held-out matches' actions are split in two. The **test half is the same
    in both conditions**. The training set is either earlier matches only
    (``clean``) or earlier matches with the held-out matches' *other* half mixed
    in (``contaminated``).

    Training-set size is equalised by dropping an equal number of earlier-match
    rows from the contaminated condition, so a difference cannot be attributed
    to having more data.

    Args:
        frame: Pooled rows carrying ``match_id``.
        held_out_matches: The project's genuine held-out matches.
        condition: ``"clean"`` or ``"contaminated"``.
        test_fraction_of_held_out: Share of held-out rows used for testing.
        seed: Reproducibility.
    """
    if condition not in CONTAMINATION_CONDITIONS:
        raise ValueError(
            f"unknown condition {condition!r}; choose from {CONTAMINATION_CONDITIONS}"
        )
    if not held_out_matches:
        raise ValueError("held_out_matches is empty")

    rng = np.random.default_rng(seed)
    in_held_out = frame["match_id"].isin(held_out_matches).to_numpy()
    held_out_index = np.flatnonzero(in_held_out)
    if held_out_index.size == 0:
        raise ValueError("no rows belong to the held-out matches")

    shuffled = rng.permutation(held_out_index)
    n_test = int(len(shuffled) * test_fraction_of_held_out)
    test_index = shuffled[:n_test]
    spare_index = shuffled[n_test:]

    test = np.zeros(len(frame), dtype=bool)
    test[test_index] = True

    earlier = np.flatnonzero(~in_held_out)
    if condition == "clean":
        train_index = earlier
    else:
        # Swap `len(spare_index)` earlier rows out for the contaminated ones, so
        # both conditions train on the same number of rows.
        dropped = rng.permutation(earlier)[len(spare_index) :]
        train_index = np.concatenate([dropped, spare_index])

    train = np.zeros(len(frame), dtype=bool)
    train[train_index] = True
    return train, test


def contamination_summary(results: list[LeakageResult]) -> dict[str, Any]:
    """How much same-match contamination inflates apparent performance.

    Unlike :func:`leakage_summary`, this compares two conditions that share a
    test set and a training-set size, so a difference is attributable to the
    contamination itself.
    """
    by_design = {r.design: r for r in results}
    clean = by_design.get("clean")
    contaminated = by_design.get("contaminated")
    if clean is None or contaminated is None:
        return {"available": False}
    inflation = clean.report.brier - contaminated.report.brier
    return {
        "available": True,
        "clean_brier": round(clean.report.brier, 6),
        "contaminated_brier": round(contaminated.report.brier, 6),
        "brier_inflation": round(inflation, 6),
        "relative_inflation": (
            round(inflation / clean.report.brier, 6) if clean.report.brier > 0 else None
        ),
        "clean_auc": (
            None if clean.report.roc_auc is None else round(clean.report.roc_auc, 6)
        ),
        "contaminated_auc": (
            None
            if contaminated.report.roc_auc is None
            else round(contaminated.report.roc_auc, 6)
        ),
        "n_test": clean.n_test,
        "train_sizes_matched": clean.n_train == contaminated.n_train,
        "note": (
            "Identical test rows and matched training-set size, so the "
            "difference is attributable to same-match contamination."
        ),
    }
