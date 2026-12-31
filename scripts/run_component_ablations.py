"""Component-level ablations: split design and freeze-frame features (§13.4).

Thin command-line entry point. All logic lives in
``beyond_the_result.evaluation.leakage``.

Covers the two §13.4 axes that require refitting:

1. **Temporal vs random split**, reported to *demonstrate* the leakage effect.
   The random designs deliberately pool evaluation data into training; their
   numbers are measurements of an error and are labelled as such.
2. **Freeze-frame features on/off**, which asks what the 360 data is actually
   worth — a question the project's reliance on the only dataset that has it
   makes load-bearing.

Both run on the pass-success component, which has the most data and is the
component every downstream `Q` depends on.

Usage:
    uv run python scripts/run_component_ablations.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from beyond_the_result.config import paths, settings
from beyond_the_result.data import splits as split_mod
from beyond_the_result.data import statsbomb as sb
from beyond_the_result.data.splits import Split
from beyond_the_result.evaluation import leakage as leak
from beyond_the_result.features.action_menu import ActionType
from beyond_the_result.features.extraction import FEATURE_COLUMNS
from beyond_the_result.models.baselines import build_success_table

#: Pooled in-domain splits. Cross-domain is deliberately excluded: mixing
#: women's matches in would confound the leakage measurement with the
#: domain shift measured separately in RQ4.
POOLED_SPLITS: tuple[Split, ...] = (
    Split.TRAIN,
    Split.VALIDATION,
    Split.TEST_IN_DOMAIN,
)

FEATURE_SETS: dict[str, tuple[str, ...]] = {
    "all": tuple(FEATURE_COLUMNS),
    "event_only": leak.EVENT_ONLY_COLUMNS,
}


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--test-fraction", type=float, default=0.25)
    parser.add_argument("--out", default=None, help="report directory")
    args = parser.parse_args(argv)

    out = Path(args.out) if args.out else (paths.reports / "ablations")
    out.mkdir(parents=True, exist_ok=True)

    print("=== pooling pass-success rows ===")
    frames = []
    for split in POOLED_SPLITS:
        frame = build_success_table(split, ActionType.PASS)
        print(f"  {split.value:16s} {len(frame):8,d} rows")
        frames.append(frame)
    pooled = pd.concat(frames, ignore_index=True)

    inventory = sb.load_match_inventory()
    held_out = {
        m.match_id
        for m in inventory
        if split_mod.split_for(m) is Split.TEST_IN_DOMAIN
    }
    print(f"  pooled {len(pooled):,} rows, {pooled['match_id'].nunique()} matches")
    print(f"  the project's own held-out matches: {len(held_out)}")

    results: list[leak.LeakageResult] = []

    print("\n=== split-design ablation (full feature set) ===")
    for design in leak.SPLIT_DESIGNS:
        train_mask, test_mask = leak.make_split(
            pooled,
            design,
            test_fraction=args.test_fraction,
            seed=args.seed,
            chronological_test_matches=held_out,
        )
        result = leak.fit_and_score(
            pooled,
            train_mask,
            test_mask,
            design=design,
            feature_set="all",
            columns=FEATURE_SETS["all"],
            seed=args.seed,
        )
        results.append(result)
        flag = "" if result.is_honest else "   <-- NOT a performance result"
        print(
            f"  {design:22s} Brier {result.report.brier:.5f}  "
            f"AUC {result.report.roc_auc or float('nan'):.4f}  "
            f"ECE {result.report.ece:.4f}  "
            f"(train {result.n_train:,} / test {result.n_test:,}){flag}"
        )

    summary = leak.leakage_summary(results)
    if summary.get("available"):
        print(
            f"\n  honest Brier is {summary['chronological_brier']:.5f}; "
            "the leaky designs appear better by:"
        )
        for design, entry in summary["designs"].items():
            print(
                f"    {design:22s} {entry['apparent_improvement']:+.5f} "
                f"({entry['relative_improvement']:+.1%} of the honest Brier)"
            )

    print("\n=== controlled contamination (identical test rows, matched train size) ===")
    print(
        "  The three-way comparison above is confounded: the designs differ in\n"
        "  which rows are tested AND how many are trained on. This isolates it."
    )
    contamination: list[leak.LeakageResult] = []
    for condition in leak.CONTAMINATION_CONDITIONS:
        train_mask, test_mask = leak.controlled_contamination_split(
            pooled,
            held_out_matches=held_out,
            condition=condition,
            seed=args.seed,
        )
        result = leak.fit_and_score(
            pooled,
            train_mask,
            test_mask,
            design=condition,
            feature_set="all",
            columns=FEATURE_SETS["all"],
            seed=args.seed,
        )
        contamination.append(result)
        print(
            f"  {condition:14s} Brier {result.report.brier:.5f}  "
            f"AUC {result.report.roc_auc or float('nan'):.4f}  "
            f"ECE {result.report.ece:.4f}  "
            f"(train {result.n_train:,} / test {result.n_test:,})"
        )
    contamination_result = leak.contamination_summary(contamination)
    if contamination_result.get("available"):
        print(
            f"\n  same-match contamination inflates Brier by "
            f"{contamination_result['brier_inflation']:+.5f} "
            f"({contamination_result['relative_inflation']:+.1%}), "
            f"AUC {contamination_result['clean_auc']:.4f} -> "
            f"{contamination_result['contaminated_auc']:.4f}; "
            f"train sizes matched: {contamination_result['train_sizes_matched']}"
        )

    print("\n=== freeze-frame feature ablation (honest split only) ===")
    train_mask, test_mask = leak.make_split(
        pooled, "chronological_match", chronological_test_matches=held_out
    )
    feature_results: list[leak.LeakageResult] = []
    for name, columns in FEATURE_SETS.items():
        result = leak.fit_and_score(
            pooled,
            train_mask,
            test_mask,
            design="chronological_match",
            feature_set=name,
            columns=columns,
            seed=args.seed,
        )
        feature_results.append(result)
        print(
            f"  {name:12s} ({len(columns):2d} features)  "
            f"Brier {result.report.brier:.5f}  "
            f"AUC {result.report.roc_auc or float('nan'):.4f}  "
            f"ECE {result.report.ece:.4f}"
        )
    frame_summary = leak.feature_set_summary(feature_results)
    if frame_summary.get("available"):
        print(
            f"\n  the {frame_summary['n_freeze_frame_features']} freeze-frame features "
            f"are worth {frame_summary['brier_improvement']:+.5f} Brier "
            f"({frame_summary['auc_event_only']:.4f} -> "
            f"{frame_summary['auc_with_freeze_frame']:.4f} AUC)"
        )

    report = {
        "random_seed": args.seed,
        "pooled_rows": len(pooled),
        "pooled_matches": int(pooled["match_id"].nunique()),
        "split_designs": [r.as_dict() for r in results],
        "leakage_summary": summary,
        "split_design_caveat": (
            "The three-way split comparison is CONFOUNDED: the designs differ in "
            "which rows are tested and in training-set size, so no difference "
            "between them is attributable to leakage. Use controlled_contamination."
        ),
        "controlled_contamination": [r.as_dict() for r in contamination],
        "contamination_summary": contamination_result,
        "feature_sets": [r.as_dict() for r in feature_results],
        "feature_set_summary": frame_summary,
    }
    destination = out / "component_ablations.json"
    destination.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
