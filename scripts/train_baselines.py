"""Fit and evaluate the Phase 2 baselines.

Thin command-line entry point. All logic lives in
``beyond_the_result.models``.

Fits:
  * the xT state-value grid, on the training split
  * pass-success baselines: base rate, logistic regression, gradient boosting

Usage:
    uv run python scripts/train_baselines.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from beyond_the_result.config import paths, settings
from beyond_the_result.data import splits as split_mod
from beyond_the_result.data import statsbomb as sb
from beyond_the_result.data.splits import Split
from beyond_the_result.models import baselines
from beyond_the_result.models.xt import ExpectedThreat


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="max matches per split")
    parser.add_argument("--out", default=None, help="results directory")
    args = parser.parse_args(argv)

    out_dir = Path(args.out) if args.out else paths.reports / "baselines"
    out_dir.mkdir(parents=True, exist_ok=True)
    results: dict[str, object] = {"random_seed": settings.random_seed}

    try:
        inventory = sb.load_match_inventory()
    except sb.StatsBombDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1
    grouped = split_mod.partition(inventory)

    def subset(split: Split) -> list:
        ms = grouped[split]
        return ms[: args.limit] if args.limit else ms

    # ---------------- xT -------------------------------------------------- #
    print("fitting xT on the training split...")
    xt = ExpectedThreat().fit(subset(Split.TRAIN))
    summary = xt.summary()
    results["expected_threat"] = summary
    print(f"  actions seen: {summary['actions_seen']:,}")
    print(f"  converged in {summary['iterations_run']} iterations: {summary['converged']}")
    print(f"  value range: {summary['value_min']:.5f} .. {summary['value_max']:.5f}")
    grid_path = out_dir / "xt_grid.json"
    with grid_path.open("w") as fh:
        json.dump({"summary": summary, "value": xt.value_grid().tolist()}, fh, indent=2)
    print(f"  wrote {grid_path}")

    # ---------------- pass success ---------------------------------------- #
    print("\nassembling pass-success tables...")
    try:
        train = baselines.build_pass_success_table(Split.TRAIN)
        evaluation = {
            "validation": baselines.build_pass_success_table(Split.VALIDATION),
            "test_in_domain": baselines.build_pass_success_table(Split.TEST_IN_DOMAIN),
            "test_cross_domain": baselines.build_pass_success_table(Split.TEST_CROSS_DOMAIN),
        }
    except (baselines.MissingDatasetError, sb.StatsBombDataError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(f"  train: {len(train):,} passes, completion rate {train.success.mean():.4f}")
    for name, frame in evaluation.items():
        print(f"  {name}: {len(frame):,} passes, completion rate {frame.success.mean():.4f}")

    print("\ntraining baselines...")
    fitted = baselines.train_pass_success_baselines(train, evaluation)

    header = f"{'model':22s}{'split':20s}{'Brier':>9s}{'skill':>8s}{'logloss':>9s}{'AUC':>7s}{'ECE':>7s}{'calib':>8s}"
    print("\n" + header)
    print("-" * len(header))
    for result in fitted:
        for split_name, report in result.reports.items():
            auc = "n/a" if report.roc_auc is None else f"{report.roc_auc:.4f}"
            print(
                f"{result.name:22s}{split_name:20s}{report.brier:9.5f}"
                f"{report.brier_skill_score:8.4f}{report.log_loss:9.5f}"
                f"{auc:>7s}{report.ece:7.4f}{report.calibration_in_the_large:8.4f}"
            )

    results["pass_success"] = [r.as_dict() for r in fitted]
    results_path = out_dir / "baseline_results.json"
    with results_path.open("w") as fh:
        json.dump(results, fh, indent=2)
    print(f"\nwrote {results_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
