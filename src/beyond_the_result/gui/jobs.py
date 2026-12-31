"""Start, watch and stop pipeline scripts, one at a time.

One at a time because the scoring step alone needs about 6 GB of memory, and
because two steps writing the same results would corrupt them.
"""

from __future__ import annotations

import fcntl
import json
import os
import re
import signal
import subprocess
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from beyond_the_result.config import PROJECT_ROOT, paths
from beyond_the_result.gui.runner import write_job
from beyond_the_result.gui.steps import Step

#: How long a new job may take to get going before it counts as lost.
START_SECONDS = 15

#: Section headings such as ``=== deep_sets ===``, which name what is training.
_SECTION = re.compile(r"^=== (.+?) ===")
_EPOCH = re.compile(r"epoch\s+(\d+)\s+.*?val (Brier|CE)\s+([\d.]+)")

#: Terminal colour codes, which a browser would show as clutter.
_COLOUR_CODE = re.compile(r"\x1b\[[0-9;]*m")


class JobError(RuntimeError):
    """A job could not be started or stopped."""


@dataclass(frozen=True)
class Job:
    """One run of one script."""

    path: Path
    key: str
    title: str
    status: str
    started: float
    finished: float | None = None
    pid: int | None = None

    @property
    def is_active(self) -> bool:
        return self.status in {"starting", "running"}

    @property
    def seconds(self) -> float:
        return max(0.0, (self.finished or time.time()) - self.started)

    @property
    def log(self) -> str:
        """The end of the log; long runs would otherwise swamp the browser."""
        path = self.path.with_suffix(".log")
        if not path.is_file():
            return ""
        with path.open("rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 200_000))
            return _COLOUR_CODE.sub("", fh.read().decode(errors="replace"))


def jobs_dir() -> Path:
    return paths.interim / "control_panel"


def _lock_is_held(directory: Path) -> bool:
    lock = directory / "lock"
    if not lock.is_file():
        return False
    with lock.open("r+") as fh:
        try:
            fcntl.flock(fh, fcntl.LOCK_SH | fcntl.LOCK_NB)
        except BlockingIOError:
            return True
    return False


def _read(path: Path, held: bool) -> Job | None:
    try:
        raw: dict[str, Any] = json.loads(path.read_text())
        status = raw["status"]
        waiting = status == "starting" and time.time() - raw["started"] < START_SECONDS
        if status in {"starting", "running"} and not held and not waiting:
            # The lock is free but no result was recorded: it may have ended
            # between our two reads, so look once more before saying so.
            raw = json.loads(path.read_text())
            status = raw["status"]
            if status in {"starting", "running"}:
                status = "interrupted"
        return Job(
            path, raw["key"], raw["title"], status, raw["started"],
            raw.get("finished"), raw.get("pid"),
        )
    except (OSError, ValueError, KeyError):
        return None


def history(limit: int = 20) -> list[Job]:
    """Recent runs, newest first."""
    directory = jobs_dir()
    if not directory.is_dir():
        return []
    held = _lock_is_held(directory)
    found = (_read(p, held) for p in sorted(directory.glob("*.json"), reverse=True)[:limit])
    return [j for j in found if j is not None]


def active() -> Job | None:
    return next((j for j in history() if j.is_active), None)


def start(step: Step) -> Job:
    """Run a step in the background. It carries on if the browser is closed."""
    running = active()
    if running:
        raise JobError(f"'{running.title}' is still running. Wait for it to finish or stop it.")
    directory = jobs_dir()
    directory.mkdir(parents=True, exist_ok=True)
    now = time.time()
    path = directory / f"{int(now * 1000)}-{step.key}.json"
    write_job(
        path,
        {
            "key": step.key,
            "title": step.title,
            "command": [sys.executable, "-u", *step.command],
            "cwd": str(PROJECT_ROOT),
            "status": "starting",
            "started": now,
        },
    )
    subprocess.Popen(
        [sys.executable, "-m", "beyond_the_result.gui.runner", str(path)],
        cwd=PROJECT_ROOT, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
        stderr=subprocess.DEVNULL, start_new_session=True,
    )
    return Job(path, step.key, step.title, "starting", now)


def stop() -> None:
    """Stop whatever is running.

    The process id is used only while the runner holds its lock, so an old id
    that now belongs to another program is never signalled.
    """
    job = active()
    if job is None or job.pid is None or not _lock_is_held(jobs_dir()):
        raise JobError("Nothing is running that can be stopped yet.")
    os.kill(job.pid, signal.SIGTERM)


def training_curve(log: str) -> list[dict[str, Any]]:
    """Validation error per epoch, for each model trained in a log."""
    rows: list[dict[str, Any]] = []
    model = 0
    name = ""
    for line in log.splitlines():
        if heading := _SECTION.match(line):
            name = heading.group(1)
            continue
        found = _EPOCH.search(line)
        if not found:
            continue
        number, metric, value = found.groups()
        if int(number) == 1:
            model += 1
        rows.append(
            {"model": max(model, 1), "name": name, "epoch": int(number), "metric": metric,
             "error": float(value)}
        )
    return rows


def describe_seconds(seconds: float) -> str:
    minutes, rest = divmod(round(seconds), 60)
    if minutes >= 60:
        return f"{minutes // 60} h {minutes % 60} min"
    return f"{minutes} min {rest} s" if minutes else f"{rest} s"
