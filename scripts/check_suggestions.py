"""Check the better-option suggestions and the tactical-foul rule on real matches.

Thin command-line entry point. All logic lives in ``beyond_the_result``.

Usage:
    uv run python scripts/check_suggestions.py

Needs the DQ tables from ``build_decision_quality.py``. Takes under a minute.
"""

from __future__ import annotations

import json
from concurrent.futures import ProcessPoolExecutor

import pandas as pd

from beyond_the_result.config import paths, settings
from beyond_the_result.data import statsbomb as sb
from beyond_the_result.data.labels import iter_outcomes
from beyond_the_result.evaluation import suggestions, tactical_fouls

SPLITS = ("validation", "test_in_domain", "test_cross_domain")


def _read(match_id: str) -> tuple[list[dict], pd.DataFrame]:
    events, frames = sb.load_events(match_id), sb.load_frame_index(match_id)
    return (
        [o.as_dict() for o in iter_outcomes(events, match_id)],
        tactical_fouls.find_fouls(match_id, events, frames),
    )


def main() -> int:
    report: dict[str, object] = {
        "suggestion_rule": {
            "min_likelihood": suggestions.MIN_LIKELIHOOD, "min_gain": suggestions.MIN_GAIN,
        },
        "foul_rule": {
            "fast_attack_seconds": tactical_fouls.FAST_ATTACK_SECONDS,
            "max_cover": tactical_fouls.MAX_COVER,
            "own_half_only_unless_counter": True,
        },
    }
    with ProcessPoolExecutor(4) as pool:
        for split in SPLITS:
            table = paths.reports / "decision_quality" / f"dq_{split}.parquet"
            if not table.is_file():
                raise SystemExit(f"{table} is missing; run scripts/build_decision_quality.py first")
            options = pd.read_parquet(table)
            read = list(pool.map(_read, options["match_id"].unique().tolist(), chunksize=4))
            outcomes = pd.DataFrame([row for rows, _ in read for row in rows])
            fouls = pd.DataFrame([row for _, f in read for row in f.to_dict("records")])
            report[split] = {
                "suggestions": suggestions.check(options, outcomes, seed=settings.random_seed),
                "tactical_fouls": tactical_fouls.check(fouls, seed=settings.random_seed),
            }
            print(split, json.dumps(report[split], indent=2))
    out = paths.reports / "suggestions" / "suggestion_check.json"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(report, indent=2) + "\n")
    print(f"wrote {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
