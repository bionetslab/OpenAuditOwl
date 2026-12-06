"""Block until a background job finishes instead of polling with `sleep`.

The audit shell has a per-command timeout, so long training/eval jobs are started
in the background. Polling them with `sleep 290` costs a full model turn per poll;
this helper blocks instead (with a heartbeat) and returns as soon as the job ends.

Usage inside the agent shell:

    python {TOOLS}/wait_for.py --pid $PID --timeout 1500
    python {TOOLS}/wait_for.py --log /tmp/job.log --until DONE --timeout 1500

Exit codes: 0 when the process is gone / the marker appears, 124 on timeout.
"""

from __future__ import annotations

import argparse
import os
import sys
import time

_TAIL_BYTES = 64 * 1024


def _pid_alive(pid: int) -> bool:
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    # A zombie still answers kill(0) until its parent reaps it; treat it as done.
    try:
        with open(f"/proc/{pid}/stat", encoding="utf-8") as stream:
            state = stream.read().rsplit(") ", 1)[1].split(" ", 1)[0]
    except (FileNotFoundError, IndexError, OSError):
        return False
    return state != "Z"


def _tail_contains(path: str, marker: str) -> bool:
    try:
        with open(path, encoding="utf-8", errors="replace") as stream:
            stream.seek(0, os.SEEK_END)
            size = stream.tell()
            stream.seek(max(0, size - _TAIL_BYTES))
            return marker in stream.read()
    except (FileNotFoundError, IsADirectoryError, PermissionError):
        return False


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="wait_for", description=__doc__.splitlines()[0])
    parser.add_argument("--pid", type=int, help="process id to wait for")
    parser.add_argument("--log", help="log file to watch (requires --until)")
    parser.add_argument("--until", help="marker that signals completion")
    parser.add_argument("--timeout", type=float, default=1500.0, help="seconds before giving up")
    parser.add_argument("--interval", type=float, default=5.0, help="poll interval in seconds")
    parser.add_argument("--quiet", action="store_true", help="no heartbeat / completion message")
    args = parser.parse_args(argv)
    if args.pid is None and not (args.log and args.until):
        parser.error("provide --pid or both --log and --until")

    start = time.monotonic()
    last_report = start
    while True:
        done = (args.pid is not None and not _pid_alive(args.pid)) or (
            bool(args.log and args.until) and _tail_contains(args.log, args.until)
        )
        if done:
            if not args.quiet:
                print(f"done after {time.monotonic() - start:.0f}s", flush=True)
            return 0
        now = time.monotonic()
        elapsed = now - start
        if elapsed >= args.timeout:
            print(f"timeout after {elapsed:.0f}s", file=sys.stderr, flush=True)
            return 124
        if not args.quiet and now - last_report >= 60:
            print(f"waiting {elapsed:.0f}s / {args.timeout:.0f}s", flush=True)
            last_report = now
        time.sleep(min(args.interval, max(0.0, args.timeout - elapsed)))


if __name__ == "__main__":
    raise SystemExit(main())
