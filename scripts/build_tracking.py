"""Build the columnar tracking store used by the 3D match viewer.

Thin command-line entry point. All logic lives in
``beyond_the_result.tracking.build``.

Reads the DFL/Sportec IDSSE XML in ``data/external/dfl-idsse`` (read-only) and
writes ``data/processed/tracking/<match>/{frames,events}.parquet`` plus
``meta.json``. Each match takes a few minutes: the positions file is 330-400 MB
of XML and is parsed once, streaming.

Usage:
    uv run python scripts/build_tracking.py --match J03WPY    # one match
    uv run python scripts/build_tracking.py --list            # what is available
    uv run python scripts/build_tracking.py                   # all seven
"""

from __future__ import annotations

import argparse
import logging
import sys
import time

from beyond_the_result.config import paths
from beyond_the_result.tracking import build as tracking_build
from beyond_the_result.tracking import sportec


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--match", action="append", dest="matches", help="match id, repeatable")
    parser.add_argument("--list", action="store_true", help="list available matches and exit")
    parser.add_argument("--overwrite", action="store_true", help="rebuild existing output")
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(message)s")

    available = sportec.discover_matches(paths.dfl_idsse)
    if not available:
        print(
            f"error: no DFL XML found in {paths.dfl_idsse}\n"
            "       run: uv run python scripts/download_data.py --dataset dfl",
            file=sys.stderr,
        )
        return 1

    if args.list:
        print(f"{len(available)} match(es) in {paths.dfl_idsse}\n")
        for match_id, files in available.items():
            meta = sportec.read_match_meta(files.metadata) if files.metadata else None
            built = (tracking_build.tracking_dir(match_id) / "frames.parquet").exists()
            title = meta.title if meta else "?"
            print(
                f"  {match_id}  {'built' if built else '     '}  "
                f"{'complete' if files.complete else 'INCOMPLETE':10s}  {title}"
            )
        return 0

    try:
        started = time.perf_counter()
        manifests = tracking_build.build_all(
            match_ids=args.matches, overwrite=args.overwrite
        )
    except (FileNotFoundError, KeyError, ValueError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print("\n=== tracking build ===")
    for m in manifests:
        mb = m["frames_bytes"] / 1e6
        print(
            f"  {m['match_id']}  objects={m['n_objects']:3d}  "
            f"rows={m['n_rows']:>9,}  "
            f"events={m['n_events_aligned']:>5,}/{m['n_events']:,} aligned  "
            f"frames.parquet={mb:6.1f} MB"
        )
        for period, bounds in sorted(m["periods"].items()):
            print(
                f"      period {period}: frames "
                f"{bounds['first_frame']:,} - {bounds['last_frame']:,}"
            )
    print(f"\n  elapsed {time.perf_counter() - started:.1f}s")
    print(f"  output  {paths.processed / 'tracking'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
