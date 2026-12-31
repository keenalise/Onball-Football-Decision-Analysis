"""Wraps one running script, so its result survives the browser and the panel.

Run as ``python -m beyond_the_result.gui.runner <job.json>``. It holds a file
lock for as long as the script runs. The lock is what the panel trusts: the
operating system releases it however this process ends, so a crash or a reboot
can never leave a job "running" for ever, and two jobs can never overlap.
"""

from __future__ import annotations

import contextlib
import fcntl
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

#: Seconds a script gets to stop politely before it is killed.
GRACE_SECONDS = 10


def write_job(path: Path, job: dict[str, Any]) -> None:
    """Replace the job file in one step, so a reader never sees half of it."""
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(job, indent=2))
    temporary.replace(path)


def main(argv: list[str]) -> int:
    path = Path(argv[0])
    job = json.loads(path.read_text())
    with (path.parent / "lock").open("w") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            write_job(path, {**job, "status": "refused", "finished": time.time()})
            return 1

        stopping = False

        def stop(_signum: int, _frame: Any) -> None:
            nonlocal stopping
            stopping = True

        signal.signal(signal.SIGTERM, stop)
        with path.with_suffix(".log").open("wb") as log:
            # Its own process group, so stopping also reaches worker processes.
            child = subprocess.Popen(
                job["command"], cwd=job["cwd"], stdout=log, stderr=subprocess.STDOUT,
                stdin=subprocess.DEVNULL, start_new_session=True,
            )
            job |= {"status": "running", "pid": os.getpid()}
            write_job(path, job)
            deadline: float | None = None
            while child.poll() is None:
                if stopping and deadline is None:
                    deadline = time.monotonic() + GRACE_SECONDS
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGTERM)
                elif deadline is not None and time.monotonic() > deadline:
                    with contextlib.suppress(ProcessLookupError):
                        os.killpg(child.pid, signal.SIGKILL)
                time.sleep(0.2)
        code = child.returncode
        status = "stopped" if stopping and code != 0 else "finished" if code == 0 else "failed"
        write_job(path, {**job, "status": status, "exit_code": code, "finished": time.time()})
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
