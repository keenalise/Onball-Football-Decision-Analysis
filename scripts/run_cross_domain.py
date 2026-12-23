"""Cross-domain transfer with the visibility confound controlled (RQ4 / O8).

Thin command-line entry point. All logic lives in
``beyond_the_result.evaluation.cross_domain``.

Compares `DQ` on the in-domain test set (men's: Euro 2024, Bundesliga 23/24)
against the cross-domain one (women's: WWC 2023, Women's Euro 2022 and 2025),
raw and **visibility-matched**.

The matching is not optional polish. Women's matches in this corpus show a mean
of 7.11 visible opponents against men's 8.33 `[MEASURED]`, so a raw gap mixes a
football difference with a camera-coverage difference. CONTEXT.md §18.3 states
plainly that reporting the second as the first "would be a real harm".

Usage:
    uv run python scripts/run_cross_domain.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from beyond_the_result.config import paths, settings
from beyond_the_result.evaluation import cross_domain as cd

#: Metrics compared across domains. `DQ` is the point; the others establish
#: whether any gap is specific to `DQ` or affects every quantity equally -- a
#: component-level shift would point at the success models, not the metric.
VALUE_COLUMNS: tuple[str, ...] = ("dq", "q_value", "p_success", "xt_added")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--dq-dir", default=None, help="where build_decision_quality.py wrote its tables"
    )
    parser.add_argument("--reference-split", default="test_in_domain")
    parser.add_argument("--target-split", default="test_cross_domain")
    parser.add_argument("--min-stratum-rows", type=int, default=cd.MIN_STRATUM_ROWS)
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--out", default=None, help="report directory")
    args = parser.parse_args(argv)

    source = Path(args.dq_dir) if args.dq_dir else (paths.reports / "decision_quality")
    out = Path(args.out) if args.out else (paths.reports / "cross_domain")
    out.mkdir(parents=True, exist_ok=True)

    frames = {}
    for label, split in (
        ("reference", args.reference_split),
        ("target", args.target_split),
    ):
        path = source / f"dq_played_{split}.parquet"
        if not path.exists():
            print(
                f"error: {path} not found. Run scripts/build_decision_quality.py "
                "with test_cross_domain included.",
                file=sys.stderr,
            )
            return 1
        frames[label] = pd.read_parquet(path)

    reference, target = frames["reference"], frames["target"]
    print(
        f"reference ({args.reference_split}): {len(reference):,} played actions, "
        f"{reference['n_visible_opponents'].mean():.2f} opponents visible"
    )
    print(
        f"target    ({args.target_split}): {len(target):,} played actions, "
        f"{target['n_visible_opponents'].mean():.2f} opponents visible"
    )

    results = {}
    for column in VALUE_COLUMNS:
        if column not in reference or column not in target:
            print(f"  (skipping {column}: not present in both tables)")
            continue
        result = cd.compare_domains(
            reference,
            target,
            value_column=column,
            reference_domain=args.reference_split,
            target_domain=args.target_split,
            min_stratum_rows=args.min_stratum_rows,
            seed=args.seed,
        )
        results[column] = result.as_dict()

        print(f"\n=== {column} ===")
        print(
            f"  raw:      reference {result.raw_reference_mean:+.6e}  "
            f"target {result.raw_target_mean:+.6e}  gap {result.raw_gap:+.6e}"
        )
        print(
            f"  matched:  target {result.matched_target_mean:+.6e}  "
            f"gap {result.matched_gap:+.6e}"
        )
        if result.gap_ci:
            print(f"  raw gap 95% CI (resampling matches): "
                  f"[{result.gap_ci[0]:+.6e}, {result.gap_ci[1]:+.6e}]")
        print(f"  {result.verdict()}")
        print(f"  {'band':>8s} {'ref n':>8s} {'tgt n':>8s} {'ref mean':>13s} "
              f"{'tgt mean':>13s} {'gap':>13s}")
        for stratum in result.strata:
            print(
                f"  {stratum.stratum:>8s} {stratum.reference_n:8,d} "
                f"{stratum.target_n:8,d} {stratum.reference_mean:+13.5e} "
                f"{stratum.target_mean:+13.5e} {stratum.gap:+13.5e}"
            )
        if result.dropped_strata:
            print(f"  dropped: {', '.join(result.dropped_strata)}")

    report = {
        "random_seed": args.seed,
        "reference_split": args.reference_split,
        "target_split": args.target_split,
        "metrics": results,
        "ethical_note": (
            "Women's matches in this corpus have systematically worse freeze-frame "
            "coverage (7.11 vs 8.33 opponents visible). Any cross-domain difference "
            "reported without visibility matching conflates a data-quality gap with "
            "a football one. CONTEXT.md §18.3."
        ),
    }
    destination = out / "cross_domain.json"
    destination.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
