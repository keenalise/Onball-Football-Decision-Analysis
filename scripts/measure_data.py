"""Measure how much of the opposition the 360 freeze frames actually show.

This bounds the whole project: the counterfactual action menu can only be built
from players the camera saw. Thin command-line entry point - all logic lives in
``beyond_the_result.data.profiling``.

Usage:
    uv run python scripts/measure_data.py
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from beyond_the_result.config import paths
from beyond_the_result.data import profiling, statsbomb


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out", default=None, help="manifest path (default: data/metadata/)")
    args = parser.parse_args(argv)

    try:
        report = profiling.measure_visibility()
    except statsbomb.StatsBombDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    header = f"{'':32s}{'on-ball':>10s}{'framed':>9s}{'mean opp':>10s}{'<6 opp':>9s}{'all 11':>9s}"

    def line(s: profiling.VisibilityStats) -> str:
        return (
            f"{s.label[:31]:32s}{s.on_ball:10,d}{s.pct_framed:8.1f}%"
            f"{s.mean_opponents:10.2f}{s.pct_below_6:8.1f}%{s.pct_all_11:8.1f}%"
        )

    print(header)
    print("-" * len(header))
    print(line(report.overall))
    print()
    for s in report.by_gender:
        print(line(s))
    print()
    for s in report.by_competition:
        print(line(s))
    if report.skipped:
        print(f"\nskipped (unparseable 360 file): {', '.join(report.skipped)}")

    out = paths.metadata / "statsbomb_visibility.json" if args.out is None else args.out
    paths.metadata.mkdir(parents=True, exist_ok=True)
    with Path(out).open("w") as fh:
        json.dump(report.as_dict(), fh, indent=2)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
