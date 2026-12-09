"""Download project datasets.

Thin command-line entry point. All logic lives in
``beyond_the_result.data.acquisition``.

Usage:
    uv run python scripts/download_data.py              # list dataset status
    uv run python scripts/download_data.py statsbomb    # download the primary corpus
"""

from __future__ import annotations

import argparse
import sys

from beyond_the_result.data import acquisition, registry


def _print_status() -> None:
    rows = registry.availability()
    width = max(len(r["slug"]) for r in rows)  # type: ignore[arg-type]
    print(f"{'dataset':<{width}}  {'status':<9}  {'size':>8}  positions")
    print("-" * (width + 34))
    for r in rows:
        size = f"{r['size_bytes'] / 1e9:.2f} GB" if r["size_bytes"] else "-"  # type: ignore[operator]
        status = "present" if r["available"] else "MISSING"
        print(f"{r['slug']:<{width}}  {status:<9}  {size:>8}  {r['positions']}")
    print("\nOnly 'statsbomb' can be downloaded by this script.")
    print("For the others see docs/datasets/ for per-dataset instructions.")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "dataset",
        nargs="?",
        choices=["statsbomb"],
        help="dataset to download; omit to print the status of all datasets",
    )
    parser.add_argument("--workers", type=int, default=None, help="parallel connections")
    args = parser.parse_args(argv)

    if args.dataset is None:
        _print_status()
        return 0

    try:
        result = acquisition.download_statsbomb_360(workers=args.workers, progress=print)
    except acquisition.AcquisitionError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    print(
        f"\n{result.matches} matches | {result.files_fetched} fetched "
        f"({result.bytes_fetched / 1e9:.2f} GB), {result.files_cached} already present, "
        f"{len(result.failures)} failed"
    )
    return 0 if result.ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
