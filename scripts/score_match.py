"""Score every on-ball decision in one match with the saved DQ models.

Thin command-line entry point. All logic lives in ``beyond_the_result``.

Usage:
    uv run python scripts/score_match.py --match-id 3930158
    uv run python scripts/score_match.py --events my_match.json --frames my_match_360.json

Writes one row per played action (CSV) and one row per option (Parquet).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from beyond_the_result.config import paths
from beyond_the_result.data.statsbomb import StatsBombDataError
from beyond_the_result.evaluation.match_scoring import (
    MatchInputError,
    load_corpus_match,
    load_match_files,
    score_match,
)
from beyond_the_result.models.bundle import BundleError, load_models


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--match-id", help="a match in the downloaded StatsBomb corpus")
    source.add_argument("--events", type=Path, help="StatsBomb-format events JSON")
    parser.add_argument("--frames", type=Path, help="matching 360 JSON; needed with --events")
    parser.add_argument("--models-dir", type=Path, default=None, help="saved model bundle")
    parser.add_argument("--out", type=Path, default=None, help="output directory")
    args = parser.parse_args(argv)
    if bool(args.events) != bool(args.frames):
        parser.error("--events and --frames must be given together")

    try:
        models = load_models(args.models_dir)
        match_input = (
            load_corpus_match(args.match_id)
            if args.match_id
            else load_match_files(args.events, args.frames)
        )
        result = score_match(match_input, models)
    except (BundleError, MatchInputError, StatsBombDataError) as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 1

    match, summary = match_input.match, result.summary
    out = args.out or (paths.reports / "match_scores")
    out.mkdir(parents=True, exist_ok=True)
    decisions_path = out / f"{match.match_id}_decisions.csv"
    options_path = out / f"{match.match_id}_options.parquet"
    result.decisions.to_csv(decisions_path, index=False)
    result.options.to_parquet(options_path, index=False)

    title = f"{match.home} v {match.away}" if match.home else match.match_id
    print(f"{title} ({match.competition_season.strip()})")
    print(f"  note: {match_input.note}")
    print(f"  decisions {summary.n_decisions:,}, options each {summary.mean_menu_size:.1f}")
    print(f"  without a 360 frame: {result.decisions_without_frame:,} (weaker menus)")
    if result.decisions_without_played_option:
        print(f"  not scored, played action not in menu: {result.decisions_without_played_option}")
    print(f"  mean DQ {summary.dq_mean:+.5f}, positive {summary.fraction_positive:.1%}")
    for action_type, value in sorted(summary.by_action_type.items()):
        print(f"    {action_type:6s} {value:+.5f}")
    print("  One match is too few decisions to rate or rank individual players.")
    print(f"wrote {decisions_path}\nwrote {options_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
