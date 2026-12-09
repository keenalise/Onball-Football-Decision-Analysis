"""Measure the contents of the downloaded corpus and write a manifest.

Thin command-line entry point. All logic lives in
``beyond_the_result.data.profiling``.

Usage:
    uv run python scripts/profile_data.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

from beyond_the_result.config import paths
from beyond_the_result.data import profiling, statsbomb


def main(argv: list[str] | None = None) -> int:
    import argparse

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--out",
        default=None,
        help="manifest path (default: data/metadata/statsbomb_360_profile.json)",
    )
    args = parser.parse_args(argv)

    try:
        profile = profiling.profile_statsbomb_360()
    except statsbomb.StatsBombDataError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    header = (
        f"{'Competition':26s}{'Season':11s}{'G':3s}{'Mt':>4s}{'Events':>10s}"
        f"{'OnBall':>10s}{'Shots':>7s}{'Frames':>9s}{'VisPl':>7s}{'<16%':>7s}"
    )
    print(header)
    print("-" * len(header))
    for c in profile.competitions:
        print(
            f"{c.competition[:25]:26s}{c.season:11s}{c.gender[0]:3s}"
            f"{c.matches:4d}{c.events:10,d}{c.on_ball:10,d}{c.shots:7,d}"
            f"{c.frames:9,d}{c.mean_visible:7.1f}{c.pct_frames_below_16:7.1f}"
        )
    print("-" * len(header))
    t = profile.totals
    print(
        f"{'TOTAL':40s}{t['matches']:4d}{t['events']:10,d}"
        f"{t['on_ball']:10,d}{t['shots']:7,d}{t['frames']:9,d}"
    )

    # Freeze frames attach to many event types, not just on-ball ones, so the only
    # meaningful ratio here is against all events. For the on-ball join rate, which
    # needs an event_uuid match, use scripts/measure_data.py.
    if t["events"]:
        print(
            f"\nFreeze-frame coverage: {t['frames']:,d} framed events "
            f"= {100 * t['frames'] / t['events']:.1f}% of all events"
        )
    for slug in profile.excluded_by_policy:
        print(f"excluded by policy: {slug}")
    for mid in profile.excluded_corrupt:
        print(f"excluded, unparseable 360 file upstream: {mid}")

    out = paths.metadata / "statsbomb_360_profile.json" if args.out is None else args.out
    paths.metadata.mkdir(parents=True, exist_ok=True)
    with Path(out).open("w") as fh:
        json.dump(profile.as_dict(), fh, indent=2)
    print(f"\nwrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
