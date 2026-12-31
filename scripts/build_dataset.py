"""Build the candidate-level dataset as partitioned Parquet.

Thin command-line entry point. All logic lives in
``beyond_the_result.data.build``.

Usage:
    uv run python scripts/build_dataset.py --limit 3     # smoke test
    uv run python scripts/build_dataset.py               # full build
"""

from __future__ import annotations

import argparse
import json
import sys
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path

from beyond_the_result.config import paths
from beyond_the_result.data import build, statsbomb
from beyond_the_result.data.splits import Split
from beyond_the_result.features.action_menu import MenuConfig


def _build_split(split: Split, **kwargs: object) -> build.BuildReport:
    return build.build_candidate_dataset(
        include_splits=frozenset({split}), progress=partial(print, flush=True), **kwargs
    )


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="max matches per split")
    parser.add_argument("--out", default=None, help="output directory")
    parser.add_argument(
        "--space-grid-step",
        type=float,
        default=MenuConfig.space_grid_step,
        help="open-space grid spacing; an ablation axis",
    )
    parser.add_argument(
        "--corridor-half-width",
        type=float,
        default=MenuConfig.corridor_half_width,
        help="passing-corridor half width; an ablation axis",
    )
    args = parser.parse_args(argv)

    cfg = MenuConfig(
        space_grid_step=args.space_grid_step,
        corridor_half_width=args.corridor_half_width,
    )
    out = Path(args.out) if args.out else None

    try:
        # Each split is its own file, so they can be built side by side.
        job = partial(_build_split, output_dir=out, menu_config=cfg, match_limit=args.limit)
        report = build.BuildReport()
        splits = sorted((s for s in Split if s is not Split.EXCLUDED), key=lambda s: s.value)
        with ProcessPoolExecutor(len(splits)) as pool:
            for part in pool.map(job, splits):
                report.merge(part)
    except statsbomb.StatsBombDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("\n=== build report ===")
    for split, rows in sorted(report.rows_by_split.items()):
        decisions = report.decisions_by_split.get(split, 0)
        matches = report.matches_by_split.get(split, 0)
        print(f"  {split:20s} {matches:4d} matches  {decisions:9,d} decisions  {rows:10,d} rows")
    print(
        f"  {'TOTAL':20s} {'':4s}          {report.total_decisions:9,d} decisions  "
        f"{report.total_rows:10,d} rows"
    )
    print(f"  mean candidates per decision: {report.mean_candidates:.2f}")
    print(f"  decisions without a freeze frame: {report.decisions_without_frame:,d}")
    print(
        f"  decisions where no candidate matched the played action: "
        f"{report.decisions_without_observed_match:,d}"
    )
    if report.skipped_corrupt:
        print(f"  skipped (corrupt 360 file upstream): {', '.join(report.skipped_corrupt)}")

    paths.metadata.mkdir(parents=True, exist_ok=True)
    manifest = paths.metadata / "candidate_dataset_build.json"
    with manifest.open("w") as fh:
        json.dump(report.as_dict(), fh, indent=2)
    print(f"\nwrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
