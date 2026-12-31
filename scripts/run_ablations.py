"""Run the §13.4 ablation grid over the `DQ` definition (Phase 5).

Thin command-line entry point. All logic lives in
``beyond_the_result.evaluation.ablations``.

Reads the scored candidate tables that ``scripts/build_decision_quality.py``
wrote, so the reference-aggregation, reference-source and menu-composition axes
need no model refitting: `q_value` and `pi_ref` are already on disk.

Two settings in the grid exist to demonstrate errors the project avoided rather
than to find a better configuration -- `reference_max` is the proposal's original
definition, and `uniform_reference` is the policy CONTEXT.md §25 forbids as a
headline.

Usage:
    uv run python scripts/run_ablations.py
    uv run python scripts/run_ablations.py --split test_in_domain
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

from beyond_the_result.config import paths, settings
from beyond_the_result.evaluation import ablations as abl
from beyond_the_result.evaluation import meta_metrics as meta

#: Splits the grid can run on. Cross-domain is included because the ablation's
#: central finding -- that a maximal reference discriminates superbly while
#: measuring the situation rather than the choice -- should be checked under
#: domain shift, not assumed to carry over from men's football.
SPLITS = ("validation", "test_in_domain", "test_cross_domain")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--splits", nargs="+", default=list(SPLITS), choices=list(SPLITS))
    parser.add_argument(
        "--dq-dir",
        default=None,
        help="where build_decision_quality.py wrote its tables",
    )
    parser.add_argument("--min-actions", type=int, default=meta.DEFAULT_MIN_ACTIONS)
    parser.add_argument("--repeats", type=int, default=meta.DEFAULT_REPEATS)
    parser.add_argument("--seed", type=int, default=settings.random_seed)
    parser.add_argument("--out", default=None, help="report directory")
    args = parser.parse_args(argv)

    source = Path(args.dq_dir) if args.dq_dir else (paths.reports / "decision_quality")
    out = Path(args.out) if args.out else (paths.reports / "ablations")
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, object] = {"random_seed": args.seed, "source": str(source)}
    per_split: dict[str, object] = {}
    skipped: list[str] = []

    for split in args.splits:
        scored_path = source / f"dq_{split}.parquet"
        played_path = source / f"dq_played_{split}.parquet"
        missing = [p for p in (scored_path, played_path) if not p.exists()]
        if missing:
            # Skip rather than abort: a split whose DQ has not been built should
            # not cost the grid the splits that have been.
            print(
                f"\n=== {split}: skipped, {missing[0].name} not found "
                "(run scripts/build_decision_quality.py) ===",
                file=sys.stderr,
            )
            skipped.append(split)
            continue

        scored = pd.read_parquet(
            scored_path,
            columns=[
                "match_id",
                "event_id",
                "candidate_index",
                "action_type",
                "observed",
                "q_value",
                "pi_ref",
            ],
        )
        identity = pd.read_parquet(
            played_path,
            columns=[
                "match_id",
                "event_id",
                "player_id",
                "position",
                *abl.COMPARISON_COLUMNS,
            ],
        )

        print(f"\n=== {split} ({len(scored):,} candidates) ===")
        results = abl.run_grid(
            scored,
            identity,
            split=split,
            min_actions=args.min_actions,
            repeats=args.repeats,
            seed=args.seed,
            progress=print,
        )

        print(
            f"\n  {'setting':20s} {'menu':>6s} {'DQ mean':>11s} {'%pos':>6s} "
            f"{'discrim':>8s} {'r(xT)':>7s} {'r(Q)':>7s} {'r(G+A)':>7s}  flag"
        )
        for result in results:
            d = result.discrimination
            by_metric = {i.against: i.correlation for i in result.independence}
            flag = "SITUATION, not choice" if result.measures_situation_not_choice else ""
            print(
                f"  {result.setting.name:20s} {result.mean_menu_size:6.2f} "
                f"{result.dq_mean:11.3e} {result.fraction_positive:6.3f} "
                f"{d.mean_correlation if d else float('nan'):8.4f} "
                f"{by_metric.get('xt_added', float('nan')):7.3f} "
                f"{by_metric.get('q_value_metric', float('nan')):7.3f} "
                f"{by_metric.get('goals_assists_per_90', float('nan')):7.3f}  {flag}"
            )

        bias = abl.max_reference_bias(results)
        if bias.get("available"):
            print(
                f"\n  max-reference bias: fraction of played actions scoring positive "
                f"falls from {bias['mean_reference_fraction_positive']:.3f} (mean) to "
                f"{bias['max_reference_fraction_positive']:.3f} (max)"
            )

        per_split[split] = {
            "results": [r.as_dict() for r in results],
            "max_reference_bias": bias,
        }

    report["splits"] = per_split
    report["skipped_splits"] = skipped
    destination = out / "ablations.json"
    destination.write_text(json.dumps(report, indent=2, default=str))
    print(f"\nwrote {destination}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
