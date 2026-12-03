"""Measure how much of the opposition a StatsBomb 360 freeze frame actually shows.

This is the central feasibility question for the project: the counterfactual action menu
can only be constructed from players the frame can see. Results feed RQ3 and the
partial-observability limitation in docs/context.md.
"""

from __future__ import annotations

import collections
import json
import statistics
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "src"))
from beyond_the_result.config import paths

SB = paths.statsbomb
ON_BALL = {"Pass", "Carry", "Shot", "Dribble"}


def main() -> None:
    inv = json.loads((SB / "match_inventory.json").read_text())
    tot = framed = 0
    opp_all: list[int] = []
    by_gender: dict[str, list] = collections.defaultdict(lambda: [0, 0, []])
    by_comp: dict[str, list] = collections.defaultdict(lambda: [0, 0, []])
    skipped: list[str] = []

    for m in inv:
        ep = SB / "events" / f"{m['match_id']}.json"
        fp = SB / "three-sixty" / f"{m['match_id']}.json"
        try:
            frames = json.loads(fp.read_text())
        except Exception:
            skipped.append(m["match_id"])
            continue
        fmap = {f["event_uuid"]: f for f in frames}
        g, c = m["gender"], f"{m['competition']} {m['season']}"
        for e in json.loads(ep.read_text()):
            if e["type"]["name"] not in ON_BALL:
                continue
            tot += 1
            by_gender[g][0] += 1
            by_comp[c][0] += 1
            frame = fmap.get(e["id"])
            if frame is None:
                continue
            framed += 1
            n_opp = sum(1 for p in frame["freeze_frame"] if not p["teammate"])
            opp_all.append(n_opp)
            by_gender[g][1] += 1
            by_gender[g][2].append(n_opp)
            by_comp[c][1] += 1
            by_comp[c][2].append(n_opp)

    def line(label: str, t: int, w: int, oc: list[int]) -> str:
        return (
            f"{label:32s}{t:9,d}{100 * w / t:8.1f}%{statistics.mean(oc):9.2f}"
            f"{100 * sum(x < 6 for x in oc) / len(oc):8.1f}%"
            f"{100 * sum(x >= 11 for x in oc) / len(oc):8.1f}%"
        )

    hdr = f"{'':32s}{'on-ball':>9s}{'framed':>9s}{'mean opp':>9s}{'<6 opp':>9s}{'all 11':>9s}"
    print(hdr)
    print("-" * len(hdr))
    print(line("ALL", tot, framed, opp_all))
    print()
    for g, (t, w, oc) in sorted(by_gender.items()):
        print(line(g, t, w, oc))
    print()
    for c, (t, w, oc) in sorted(by_comp.items(), key=lambda kv: -kv[1][0]):
        print(line(c, t, w, oc))
    if skipped:
        print(f"\nskipped (unparseable 360 file): {', '.join(skipped)}")


if __name__ == "__main__":
    main()
