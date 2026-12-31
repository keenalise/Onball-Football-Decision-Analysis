"""Build the per-decision player-set table as partitioned Parquet.

Thin command-line entry point. All logic lives in
``beyond_the_result.data.player_sets``.

This table is the substrate for the set-based models (MODEL_RESEARCH.md §8.3,
§8.4). It holds the freeze-frame players themselves rather than the aggregates
the candidate table carries.

Usage:
    uv run python scripts/build_player_sets.py --limit 3   # smoke test
    uv run python scripts/build_player_sets.py             # full build
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from beyond_the_result.config import paths
from beyond_the_result.data import player_sets, statsbomb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--limit", type=int, default=None, help="max matches per split")
    parser.add_argument("--out", default=None, help="output directory")
    args = parser.parse_args(argv)

    out = Path(args.out) if args.out else None

    try:
        report = player_sets.build_player_set_table(
            output_dir=out, match_limit=args.limit, progress=print
        )
    except statsbomb.StatsBombDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("\n=== player-set report ===")
    for split, decisions in sorted(report.decisions_by_split.items()):
        matches = report.matches_by_split.get(split, 0)
        print(
            f"  {split:20s} {matches:4d} matches  {decisions:9,d} decisions  "
            f"{report.mean_players(split):5.2f} players/decision"
        )
    print(f"  {'TOTAL':20s} {report.total_decisions:,} decisions")
    print(f"  decisions without a 360 frame: {report.decisions_without_frame:,}")
    if report.skipped_corrupt:
        print(f"  skipped (corrupt 360 file): {len(report.skipped_corrupt)}")

    # Deliberately NOT inside the dataset directory: a stray non-Parquet file
    # there makes `ds.dataset(...)` fail to infer a schema at all.
    paths.metadata.mkdir(parents=True, exist_ok=True)
    manifest = paths.metadata / "player_set_build.json"
    with manifest.open("w") as fh:
        json.dump(report.as_dict(), fh, indent=2)
    print(f"\nwrote {manifest}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
