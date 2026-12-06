"""``run.json``: the durable identity and phase history of one review."""

from __future__ import annotations

import fcntl
import hashlib
import json
import logging
import threading
from pathlib import Path
from typing import Any, Mapping

from .config import ReviewConfig
from .findings import now, write_json
from .inputs import fingerprint
from .logging_setup import LOG_NAME
from .runtime import TOOLS

logger = logging.getLogger(__name__)

WAITING = "waiting"
RUNNING = "running"
COMPLETED = "completed"
FAILED = "failed"

PRE_EXISTING = frozenset({".run.lock", LOG_NAME})


def read_json(path: Path) -> dict:
    if path.is_symlink():
        raise ValueError(f"Expected regular output file, got symlink: {path}")
    return json.loads(path.read_text(encoding="utf-8"))


def artifact_hash(path: Path) -> str:
    if path.is_symlink():
        raise ValueError(f"Expected regular output file, got symlink: {path}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def scratch_hash(path: Path) -> str:
    """Hash a scratch artifact, tolerating symlinks."""
    if path.is_symlink():
        return hashlib.sha256(b"symlink\0" + str(path.readlink()).encode("utf-8")).hexdigest()
    return artifact_hash(path)


def inputs_digest(values: Mapping[str, str]) -> str:
    """Stable digest of a phase's inputs, so a changed upstream phase is detected."""
    digest = hashlib.sha256()
    for name in sorted(values):
        digest.update(f"{name}\0{values[name]}\n".encode("utf-8"))
    return digest.hexdigest()


PROJECT_FILES = ("pyproject.toml", "uv.lock")


def _project_root() -> Path | None:
    for parent in TOOLS.parents:
        if all((parent / name).is_file() for name in PROJECT_FILES):
            return parent
    return None


def method_digest() -> str:
    """Hash the packaged method that produced a run: code, prompts and dependency pins."""
    digest = hashlib.sha256()
    for path in sorted(TOOLS.rglob("*")):
        if path.is_file() and path.suffix in {".py", ".md"}:
            digest.update(path.relative_to(TOOLS).as_posix().encode() + path.read_bytes())
    root = _project_root()
    for name in PROJECT_FILES if root is not None else ():
        digest.update(name.encode() + (root / name).read_bytes())
    return digest.hexdigest()


def identity_for(paper: Path, config: ReviewConfig) -> dict[str, Any]:
    return {
        "paper": str(paper),
        "input_snapshot": fingerprint(paper),
        "config": config.model_dump(mode="json"),
        "method_sha256": method_digest(),
    }


class RunLog:
    """The single writer of ``run.json``, holding the run's exclusive lock."""

    def __init__(self, path: Path, status: dict, handle) -> None:
        self.path = path
        self.status = status
        self._handle = handle
        self._lock = threading.RLock()

    @classmethod
    def open(cls, output: Path, identity: dict, *, resume: bool) -> "RunLog":
        output.mkdir(parents=True, exist_ok=True)
        lock_path = output / ".run.lock"
        handle = lock_path.open("w")
        try:
            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            handle.close()
            raise ValueError(f"Another review owns {output}") from exc
        try:
            return cls._load(output, identity, resume, handle)
        except BaseException:
            handle.close()
            raise

    @classmethod
    def _load(cls, output: Path, identity: dict, resume: bool, handle) -> "RunLog":
        status_path = output / "run.json"
        if status_path.exists():
            if not resume:
                raise ValueError("Run already exists; use --resume or choose a new output directory")
            status = read_json(status_path)
            changed = [key for key, value in identity.items() if status.get(key) != value]
            if changed:
                logger.error("identity_mismatch fields=%s", ",".join(changed))
                raise ValueError("Cannot resume: inputs, config, or openauditowl implementation changed")
            logger.info("run_opened mode=resume output=%s", output)
        else:
            if any(path.name not in PRE_EXISTING for path in output.iterdir()):
                raise ValueError("New output directory must be empty")
            status = identity | {"started_at": now(), "phases": {}}
            logger.info("run_opened mode=new output=%s", output)
        log = cls(status_path, status, handle)
        log.save()
        return log

    def close(self) -> None:
        handle, self._handle = self._handle, None
        if handle is None:
            return
        try:
            fcntl.flock(handle.fileno(), fcntl.LOCK_UN)
        except OSError:  # pragma: no cover - closing drops the lock anyway
            pass
        finally:
            handle.close()

    def __enter__(self) -> "RunLog":
        return self

    def __exit__(self, *exc_info) -> None:
        self.close()

    def phase(self, phase: str) -> dict:
        with self._lock:
            return dict(self.status.get("phases", {}).get(phase, {}))

    def record(self, phase: str, **fields) -> dict:
        """Merge ``fields`` into one phase record and publish the document."""
        with self._lock:
            record = self.status.setdefault("phases", {}).setdefault(phase, {})
            record.update(fields)
            self.save()
            return dict(record)

    def set_run(self, **fields) -> dict:
        with self._lock:
            self.status.update(fields)
            self.save()
            return self.status

    def mark_failed(self, phase: str, error: BaseException) -> None:
        self.record(phase, status=FAILED, error=f"{type(error).__name__}: {error}")
        self.set_run(status=FAILED)

    def save(self) -> None:
        with self._lock:
            write_json(self.path, self.status)
