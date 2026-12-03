"""Measure the acquired datasets and emit a verified inventory.

Every number this script prints is measured from files on disk -- nothing is taken
from a publication. Output feeds docs/datasets/dataset_metadata.md and docs/research/dataset_analysis.md.
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from beyond_the_result.config import paths

ROOT = paths.root
SB = paths.statsbomb

ON_BALL = {"Pass", "Carry", "Shot", "Dribble"}
CORRUPT: list[tuple[str, str, str, str]] = []


def main() -> None:
    inv = json.loads((SB / "match_inventory.json").read_text())
    by_comp: dict[tuple[str, str, str], list[dict]] = collections.defaultdict(list)
    for m in inv:
        by_comp[(m["competition"], m["season"], m["gender"])].append(m)

    ev_dir, ff_dir = SB / "events", SB / "three-sixty"
    totals = collections.Counter()
    rows = []

    for key, matches in sorted(by_comp.items()):
        n_ev = n_ob = n_shot = n_frames = 0
        vis_counts: list[int] = []
        ok = 0
        for m in matches:
            ep, fp = ev_dir / f"{m['match_id']}.json", ff_dir / f"{m['match_id']}.json"
            if not (ep.exists() and fp.exists()):
                continue
            ok += 1
            events = json.loads(ep.read_text())
            m_ob = sum(1 for e in events if e["type"]["name"] in ON_BALL)
            m_shot = sum(1 for e in events if e["type"]["name"] == "Shot")
            n_ev += len(events)
            try:
                frames = json.loads(fp.read_text())
            except json.JSONDecodeError as exc:
                # Known upstream corruption; see docs/datasets/dataset_metadata.md
                CORRUPT.append((m["match_id"], key[0], key[1], str(exc)[:70]))
                ok -= 1
                n_ev -= len(events)
                continue
            n_ob += m_ob
            n_shot += m_shot
            n_frames += len(frames)
            vis_counts += [len(f["freeze_frame"]) for f in frames]
        if not ok:
            continue
        rows.append(
            {
                "competition": key[0],
                "season": key[1],
                "gender": key[2],
                "matches": ok,
                "events": n_ev,
                "on_ball": n_ob,
                "shots": n_shot,
                "frames": n_frames,
                "mean_visible": statistics.mean(vis_counts) if vis_counts else 0.0,
                "pct_frames_lt_16": (
                    100 * sum(v < 16 for v in vis_counts) / len(vis_counts) if vis_counts else 0.0
                ),
            }
        )
        totals["matches"] += ok
        totals["events"] += n_ev
        totals["on_ball"] += n_ob
        totals["shots"] += n_shot
        totals["frames"] += n_frames

    hdr = (
        f"{'Competition':26s}{'Season':11s}{'G':3s}{'Mt':>4s}{'Events':>9s}"
        f"{'OnBall':>9s}{'Shots':>7s}{'Frames':>8s}{'VisPl':>7s}{'<16%':>7s}"
    )
    print(hdr)
    print("-" * len(hdr))
    for r in sorted(rows, key=lambda x: -x["matches"]):
        print(
            f"{r['competition'][:25]:26s}{r['season']:11s}{r['gender'][0]:3s}"
            f"{r['matches']:4d}{r['events']:9,d}{r['on_ball']:9,d}{r['shots']:7,d}"
            f"{r['frames']:8,d}{r['mean_visible']:7.1f}{r['pct_frames_lt_16']:7.1f}"
        )
    print("-" * len(hdr))
    print(
        f"{'TOTAL':37s}{'':3s}{totals['matches']:4d}{totals['events']:9,d}"
        f"{totals['on_ball']:9,d}{totals['shots']:7,d}{totals['frames']:8,d}"
    )
    # NB: frames attach to many event types, not just on-ball ones, so the only
    # meaningful coverage figure is against all events. The on-ball join rate has
    # to be computed by matching event_uuid -- see scripts/measure_visibility.py.
    print(
        f"\nFreeze-frame coverage: {totals['frames']:,d} framed events "
        f"= {100 * totals['frames'] / totals['events']:.1f}% of all events"
    )
    (paths.metadata / "statsbomb_360_profile.json").write_text(
        json.dumps({"rows": rows, "totals": dict(totals)}, indent=2)
    )
    if CORRUPT:
        print(f"\nEXCLUDED {len(CORRUPT)} match(es) -- unparseable 360 file upstream:")
        for mid, comp, season, err in CORRUPT:
            print(f"  match {mid} ({comp} {season}): {err}")
    print("\nwrote data/metadata/statsbomb_360_profile.json")


if __name__ == "__main__":
    main()
