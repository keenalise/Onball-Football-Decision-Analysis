"""Downloading the StatsBomb open-data subset that carries 360 freeze frames.

Writes original files verbatim under ``data/raw/statsbomb/`` and modifies nothing.
The operation is idempotent: files already present are left alone, so a repeated
run costs one directory listing per file and resumes a partial download.

Only StatsBomb is scripted. The five external datasets need a browser, a form, or
a git clone - see ``docs/datasets/`` for per-dataset instructions.
"""

from __future__ import annotations

import json
import time
import urllib.error
import urllib.request
from collections.abc import Callable
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from pathlib import Path

from beyond_the_result.config import paths, settings

_LICENCE_URL = "https://raw.githubusercontent.com/statsbomb/open-data/master/LICENSE.pdf"
_TREE_API = "https://api.github.com/repos/statsbomb/open-data/git/trees/master?recursive=1"


class AcquisitionError(RuntimeError):
    """A download step failed in a way the caller cannot retry past."""


@dataclass
class DownloadResult:
    """Outcome of a corpus download."""

    matches: int = 0
    files_requested: int = 0
    files_fetched: int = 0
    files_cached: int = 0
    bytes_fetched: int = 0
    failures: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return not self.failures


def _fetch(url: str, dest: Path, *, retries: int = 3, timeout: int = 120) -> tuple[int, str]:
    """Fetch ``url`` to ``dest`` unless already present. Returns ``(bytes, status)``.

    Writes via a temporary file then renames, so an interrupted run never leaves a
    truncated file that a later run would mistake for complete.
    """
    if dest.exists() and dest.stat().st_size > 0:
        return dest.stat().st_size, "cached"

    dest.parent.mkdir(parents=True, exist_ok=True)
    last_error = ""
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(url, timeout=timeout) as response:
                payload = response.read()
            tmp = dest.with_suffix(dest.suffix + ".part")
            tmp.write_bytes(payload)
            tmp.replace(dest)
            return len(payload), "fetched"
        except (urllib.error.URLError, OSError, TimeoutError) as exc:
            last_error = str(exc)
            if attempt < retries:
                time.sleep(2 * (attempt + 1))
    return 0, f"failed: {last_error}"


def _read_json_url(url: str, *, timeout: int = 180) -> object:
    try:
        with urllib.request.urlopen(url, timeout=timeout) as response:
            return json.load(response)
    except (urllib.error.URLError, OSError, TimeoutError, json.JSONDecodeError) as exc:
        raise AcquisitionError(f"could not read {url}: {exc}") from exc


def _match_ids_with_frames() -> set[str]:
    """Which match ids actually ship a three-sixty file.

    `competitions.json` advertises 360 availability per competition-season, but the
    repository does not always deliver it, so the file tree is the real authority.
    """
    tree = _read_json_url(_TREE_API)
    if not isinstance(tree, dict) or "tree" not in tree:
        raise AcquisitionError("unexpected response from the GitHub tree API")
    return {
        node["path"].rsplit("/", 1)[-1].removesuffix(".json")
        for node in tree["tree"]
        if node["path"].startswith("data/three-sixty/")
    }


def download_statsbomb_360(
    *,
    workers: int | None = None,
    progress: Callable[[str], None] | None = None,
) -> DownloadResult:
    """Download every StatsBomb match that carries 360 freeze frames.

    Args:
        workers: Parallel connections. Defaults to ``settings.n_jobs``.
        progress: Optional sink for progress lines.
    """
    say = progress or (lambda _msg: None)
    workers = workers or settings.n_jobs
    base = settings.statsbomb_base_url
    root = paths.statsbomb
    root.mkdir(parents=True, exist_ok=True)
    result = DownloadResult()

    _fetch(f"{base}/competitions.json", root / "competitions.json")
    _fetch(_LICENCE_URL, root / "LICENSE.pdf")

    competitions = json.loads((root / "competitions.json").read_text())
    advertised = [c for c in competitions if c.get("match_available_360")]
    say(f"competition-seasons advertising 360 data: {len(advertised)}")

    have_frames = _match_ids_with_frames()
    say(f"matches with a three-sixty file in the repository: {len(have_frames)}")

    jobs: list[tuple[str, Path]] = []
    inventory: list[dict[str, object]] = []
    for comp in advertised:
        cid, sid = comp["competition_id"], comp["season_id"]
        matches_file = root / "matches" / str(cid) / f"{sid}.json"
        _fetch(f"{base}/matches/{cid}/{sid}.json", matches_file)
        if not matches_file.is_file():
            say(f"  warning: could not fetch match list for competition {cid}/{sid}")
            continue
        for match in json.loads(matches_file.read_text()):
            mid = str(match["match_id"])
            if mid not in have_frames:
                continue
            inventory.append(
                {
                    "match_id": mid,
                    "competition": comp["competition_name"],
                    "season": comp["season_name"],
                    "gender": comp["competition_gender"],
                    "date": match.get("match_date"),
                    "home": match["home_team"]["home_team_name"],
                    "away": match["away_team"]["away_team_name"],
                }
            )
            jobs += [
                (f"{base}/events/{mid}.json", root / "events" / f"{mid}.json"),
                (f"{base}/lineups/{mid}.json", root / "lineups" / f"{mid}.json"),
                (f"{base}/three-sixty/{mid}.json", root / "three-sixty" / f"{mid}.json"),
            ]

    (root / "match_inventory.json").write_text(json.dumps(inventory, indent=2))
    result.matches = len(inventory)
    result.files_requested = len(jobs)
    say(f"queued {len(jobs)} files for {len(inventory)} matches")

    done = 0
    with ThreadPoolExecutor(max_workers=workers) as pool:
        futures = {pool.submit(_fetch, url, dest): dest for url, dest in jobs}
        for future in as_completed(futures):
            nbytes, status = future.result()
            done += 1
            if status == "fetched":
                result.files_fetched += 1
                result.bytes_fetched += nbytes
            elif status == "cached":
                result.files_cached += 1
            else:
                result.failures.append(f"{futures[future]}: {status}")
            if done % 100 == 0:
                say(
                    f"  {done}/{len(jobs)} files, "
                    f"{result.bytes_fetched / 1e9:.2f} GB fetched, "
                    f"{len(result.failures)} failed"
                )

    if result.failures:
        (root / "download_failures.txt").write_text("\n".join(result.failures))
        say(f"recorded {len(result.failures)} failures in download_failures.txt")
    return result
