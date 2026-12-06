"""Job-wide cap on concurrent agents, shared across processes.

One lock file per slot in ``REVIEW_SLOT_DIR``. A process holds a slot while it
keeps a ``flock``. The kernel drops the lock when the process dies, so a kill
leaves no stale lease. Busy phases wait (jittered) until a slot frees or the
deadline passes. Without ``REVIEW_SLOT_DIR`` the cap is disabled.
"""

from __future__ import annotations

import fcntl
import logging
import os
import random
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator

logger = logging.getLogger(__name__)

DEFAULT_LIMIT = 8
DEFAULT_POLL_S = 5.0
QUEUE_REPORT_S = 60.0
SLOT_PREFIX = "agent-"
SLOT_SUFFIX = ".lock"
SLOT_DIR_ENV = "REVIEW_SLOT_DIR"
MAX_AGENTS_ENV = "REVIEW_MAX_AGENTS"
DEADLINE_ENV = "REVIEW_JOB_DEADLINE"

HOST_ONLY_ENV: tuple[str, ...] = (SLOT_DIR_ENV, MAX_AGENTS_ENV, DEADLINE_ENV, "REVIEW_AGENT_ROOT")


class SlotTimeout(RuntimeError):
    """No agent slot became free before the job deadline."""


class SlotPoolError(RuntimeError):
    """The configured pool is unusable; the launcher has to create it."""


class SlotLease:
    """One held agent slot. ``release`` is idempotent and never raises."""

    def __init__(self, slot: int, path: Path | None, handle) -> None:
        self.slot = slot
        self.path = path
        self._handle = handle

    def release(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        if self.slot >= 0:
            logger.debug("slot_released slot=%d", self.slot)
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:  # pragma: no cover - closing drops the lock anyway
            pass
        finally:
            handle.close()


class AgentSlots:
    """The job-wide pool of agent slots; a lease is one running agent."""

    def __init__(
        self,
        directory: Path | None,
        limit: int = DEFAULT_LIMIT,
        poll_s: float = DEFAULT_POLL_S,
    ) -> None:
        self.directory = Path(directory) if directory is not None else None
        self.limit = max(1, int(limit))
        self.poll_s = max(0.0, float(poll_s))

    @classmethod
    def from_environment(cls) -> "AgentSlots":
        directory = os.environ.get(SLOT_DIR_ENV) or None
        try:
            limit = int(os.environ.get(MAX_AGENTS_ENV, DEFAULT_LIMIT))
        except ValueError:
            logger.warning("Invalid %s; using %d agents", MAX_AGENTS_ENV, DEFAULT_LIMIT)
            limit = DEFAULT_LIMIT
        slots = cls(Path(directory) if directory else None, limit)
        if not slots.enabled:
            logger.debug("pool_disabled reason=no_%s", SLOT_DIR_ENV)
        slots.prepare()
        return slots

    @property
    def enabled(self) -> bool:
        return self.directory is not None

    def prepare(self) -> None:
        """Make sure every slot file exists, creating it only when needed."""
        if not self.enabled:
            return
        assert self.directory is not None
        try:
            self.directory.mkdir(parents=True, exist_ok=True)
        except OSError:
            pass  # a read-only mount is fine as long as the files are there
        for index in range(self.limit):
            path = self._path(index)
            if path.exists():
                continue
            try:
                path.touch()
            except OSError as exc:
                raise SlotPoolError(
                    f"Agent slot {path} is missing and {self.directory} is not writable "
                    f"({exc}); the launcher must create {self.limit} slot files"
                ) from exc

    @contextmanager
    def lease(self, owner: str, *, deadline: float | None = None) -> Iterator[SlotLease]:
        """Hold one slot for the duration of the block, queueing for a free one."""
        if not self.enabled:
            yield SlotLease(-1, None, None)
            return
        lease = self._acquire(owner, deadline)
        logger.info("Holding agent slot %d/%d for %s", lease.slot + 1, self.limit, owner)
        try:
            yield lease
        finally:
            lease.release()

    def _path(self, slot: int) -> Path:
        assert self.directory is not None
        return self.directory / f"{SLOT_PREFIX}{slot}{SLOT_SUFFIX}"

    def _acquire(self, owner: str, deadline: float | None) -> SlotLease:
        started = time.time()
        next_report = started + QUEUE_REPORT_S
        queued = False
        while True:
            for slot in range(self.limit):
                lease = self._take(slot, owner)
                if lease is not None:
                    if queued:
                        logger.info("Got an agent slot after %ds (%s)", time.time() - started, owner)
                    return lease
            # The queue: every slot is busy, so wait for one to be released.
            now = time.time()
            if not queued:
                logger.info("Queued for an agent slot: all %d are busy, waiting (%s)", self.limit, owner)
                queued = True
            elif now >= next_report:
                logger.info("Still queued for an agent slot after %ds (%s)", int(now - started), owner)
                next_report = now + QUEUE_REPORT_S
            if deadline is not None and now + self.poll_s >= deadline:
                raise SlotTimeout(
                    f"No agent slot became free while {owner} queued for "
                    f"{int(now - started)}s; the job deadline leaves no room to run it"
                )
            # Jitter the retry so eight waiters do not poll in lockstep.
            time.sleep(self.poll_s * (0.5 + random.random() * 0.5))

    def _take(self, slot: int, owner: str) -> SlotLease | None:
        path = self._path(slot)
        try:
            handle = path.open("a+", encoding="utf-8")
        except OSError:
            # Read-only pool (the cluster): locking needs no write access.
            handle = path.open("rb")
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except (BlockingIOError, OSError):
            handle.close()
            return None
        if handle.writable():
            try:
                handle.seek(0)
                handle.truncate()
                handle.write(f"{owner}\n")
                handle.flush()
            except OSError:  # pragma: no cover - observability only
                logger.debug("Cannot write the owner header for slot %d", slot)
        return SlotLease(slot, path, handle)


def job_deadline() -> float | None:
    """The job wall-clock deadline as an epoch timestamp, if the launcher set one."""
    raw = os.environ.get(DEADLINE_ENV)
    if not raw:
        return None
    try:
        return float(raw)
    except ValueError:
        logger.warning("Ignoring malformed %s=%r", DEADLINE_ENV, raw)
        return None
