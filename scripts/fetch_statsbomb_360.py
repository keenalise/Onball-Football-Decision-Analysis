"""Download the StatsBomb Open Data subset that carries 360 freeze-frame context.

Only the 426 matches that have a three-sixty file are fetched, together with their
event and lineup files and the parent matches/competitions indexes. Original files
are written verbatim under datasets/raw/statsbomb/ -- nothing is modified.

Source : https://github.com/statsbomb/open-data
Licence: StatsBomb Open Data Licence (see datasets/raw/statsbomb/LICENSE.pdf).
         Attribution to StatsBomb is required in any published output.
"""
from __future__ import annotations

import json
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

RAW = "https://raw.githubusercontent.com/statsbomb/open-data/master/data"
ROOT = Path(__file__).resolve().parent.parent / "datasets" / "raw" / "statsbomb"
WORKERS = 8


def get(url: str, dest: Path) -> tuple[str, int, str]:
    """Fetch url -> dest unless already present. Returns (dest, bytes, status)."""
    if dest.exists() and dest.stat().st_size > 0:
        return (str(dest), dest.stat().st_size, "cached")
    dest.parent.mkdir(parents=True, exist_ok=True)
    for attempt in range(4):
        try:
            with urllib.request.urlopen(url, timeout=120) as r:
                data = r.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(data)
            tmp.rename(dest)
            return (str(dest), len(data), "ok")
        except Exception as exc:  # noqa: BLE001 - retry on any transport error
            if attempt == 3:
                return (str(dest), 0, f"FAILED {exc}")
            time.sleep(2 * (attempt + 1))
    return (str(dest), 0, "FAILED")


def main() -> int:
    ROOT.mkdir(parents=True, exist_ok=True)
    get(f"{RAW}/competitions.json", ROOT / "competitions.json")
    get(
        "https://raw.githubusercontent.com/statsbomb/open-data/master/LICENSE.pdf",
        ROOT / "LICENSE.pdf",
    )

    comps = json.loads((ROOT / "competitions.json").read_text())
    targets = [c for c in comps if c.get("match_available_360")]
    print(f"competition-seasons advertising 360 data: {len(targets)}", flush=True)

    # Which match_ids actually have a three-sixty file in the repo?
    with urllib.request.urlopen(
        "https://api.github.com/repos/statsbomb/open-data/git/trees/master?recursive=1",
        timeout=180,
    ) as r:
        tree = json.load(r)
    have_360 = {
        n["path"].rsplit("/", 1)[-1][:-5]
        for n in tree["tree"]
        if n["path"].startswith("data/three-sixty/")
    }
    print(f"matches with a three-sixty file: {len(have_360)}", flush=True)

    jobs: list[tuple[str, Path]] = []
    inventory: list[dict] = []
    for c in targets:
        cid, sid = c["competition_id"], c["season_id"]
        mpath = ROOT / "matches" / str(cid) / f"{sid}.json"
        get(f"{RAW}/matches/{cid}/{sid}.json", mpath)
        for m in json.loads(mpath.read_text()):
            mid = str(m["match_id"])
            if mid not in have_360:
                continue
            inventory.append(
                {
                    "match_id": mid,
                    "competition": c["competition_name"],
                    "season": c["season_name"],
                    "gender": c["competition_gender"],
                    "date": m.get("match_date"),
                    "home": m["home_team"]["home_team_name"],
                    "away": m["away_team"]["away_team_name"],
                }
            )
            jobs += [
                (f"{RAW}/events/{mid}.json", ROOT / "events" / f"{mid}.json"),
                (f"{RAW}/lineups/{mid}.json", ROOT / "lineups" / f"{mid}.json"),
                (f"{RAW}/three-sixty/{mid}.json", ROOT / "three-sixty" / f"{mid}.json"),
            ]

    (ROOT / "match_inventory.json").write_text(json.dumps(inventory, indent=2))
    print(f"queued {len(jobs)} files for {len(inventory)} matches", flush=True)

    done = failed = total_bytes = 0
    failures: list[str] = []
    with ThreadPoolExecutor(max_workers=WORKERS) as pool:
        futs = {pool.submit(get, u, d): d for u, d in jobs}
        for f in as_completed(futs):
            path, nbytes, status = f.result()
            done += 1
            total_bytes += nbytes
            if status.startswith("FAILED"):
                failed += 1
                failures.append(f"{path}: {status}")
            if done % 100 == 0:
                print(
                    f"  {done}/{len(jobs)} files, {total_bytes/1e9:.2f} GB, {failed} failed",
                    flush=True,
                )

    print(f"DONE {done} files, {total_bytes/1e9:.2f} GB, {failed} failed", flush=True)
    if failures:
        (ROOT / "download_failures.txt").write_text("\n".join(failures))
        print("failures recorded in download_failures.txt", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
