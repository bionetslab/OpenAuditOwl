"""One traceable log per container."""

from __future__ import annotations

import contextlib
import contextvars
import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Iterator

LOG_NAME = "review.log"
LEVEL_ENV = "REVIEW_LOG_LEVEL"
FILE_ENV = "REVIEW_LOG_FILE"
CONTEXT_FIELDS = ("paper", "phase", "slot")

DATE_FORMAT = "%Y-%m-%dT%H:%M:%S"
LINE_FORMAT = "%(asctime)s.%(msecs)03dZ %(levelname)-7s %(name)s:%(funcName)s:%(lineno)d %(context)s | %(message)s"

#: Third-party loggers that are noisy at INFO. Pinned explicitly so the review
#: level can be raised to DEBUG without drowning in HTTP request lines.
NOISY_LOGGERS: dict[str, int] = {
    "httpx": logging.WARNING,
    "httpcore": logging.WARNING,
    "urllib3": logging.WARNING,
    "LiteLLM": logging.WARNING,
    "litellm": logging.WARNING,
    "asyncio": logging.WARNING,
    "multipart": logging.WARNING,
    "filelock": logging.WARNING,
    "fsspec": logging.WARNING,
    "huggingface_hub": logging.WARNING,
    "transformers": logging.WARNING,
    # mini-swe-agent uses un-namespaced module names. Its debug level prints every
    # message dictionary; keep it quiet below INFO.
    "agent": logging.INFO,
    "litellm_model": logging.INFO,
    "minisweagent": logging.INFO,
}

_logger = logging.getLogger(__name__)
_context: contextvars.ContextVar[dict[str, str]] = contextvars.ContextVar("review_log_context", default={})
_owned_handlers: list[logging.Handler] = []
_excepthooks_installed = False


def log_context(**fields: str | int | None) -> contextlib.AbstractContextManager[None]:
    """Attach fields (``paper``, ``phase``, ``slot``) to every record in the block.

    Nested blocks merge. Contexts are per-thread, so each audit arm sets its own and
    the two arms' lines never borrow each other's phase name.
    """
    return _log_context(fields)


@contextlib.contextmanager
def _log_context(fields: dict[str, str | int | None]) -> Iterator[None]:
    current = _context.get()
    merged = {**current, **{k: v for k, v in fields.items() if v is not None}}
    token = _context.set({key: str(value) for key, value in merged.items()})
    try:
        yield
    finally:
        _context.reset(token)


class ContextFilter(logging.Filter):
    """Render the current context fields into every record."""

    def filter(self, record: logging.LogRecord) -> bool:
        values = _context.get()
        rendered = " ".join(f"{key}={values[key]}" for key in CONTEXT_FIELDS if key in values)
        record.context = rendered or "-"
        return True


def _formatter() -> logging.Formatter:
    formatter = logging.Formatter(LINE_FORMAT, datefmt=DATE_FORMAT)
    formatter.converter = time.gmtime  # records are UTC, whatever the node's TZ
    return formatter


def configure_logging(
    *,
    log_file: Path | None = None,
    level: str | int | None = None,
    quiet: bool = False,
) -> Path | None:
    """Install the framework's handlers; safe to call repeatedly.

    ``quiet`` drops the console handler, which is what a job wants when the
    launcher already redirects stdout and only the structured file matters.
    """
    resolved_level = _level(level)
    root = logging.getLogger()
    for handler in _owned_handlers:
        root.removeHandler(handler)
        handler.close()
    _owned_handlers.clear()

    formatter = _formatter()
    if not quiet:
        _add(root, logging.StreamHandler(sys.stderr), formatter)
    path = Path(log_file) if log_file is not None else None
    if path is not None:
        path.parent.mkdir(parents=True, exist_ok=True)
        # Append, line-buffered by the handler: a killed process keeps everything
        # it had written, and --resume continues the same narrative.
        _add(root, logging.FileHandler(path, mode="a", encoding="utf-8"), formatter)

    root.setLevel(resolved_level)
    for name, pinned in NOISY_LOGGERS.items():
        logging.getLogger(name).setLevel(max(resolved_level, pinned))
    logging.captureWarnings(True)
    _install_excepthooks()
    return path


def owned_handlers() -> tuple[logging.Handler, ...]:
    """The handlers this module installed (not ``caplog``'s or a caller's)."""
    return tuple(_owned_handlers)


def _add(root: logging.Logger, handler: logging.Handler, formatter: logging.Formatter) -> None:
    handler.setFormatter(formatter)
    handler.setLevel(logging.NOTSET)
    # Filters run on the handler, before its formatter: every line this handler
    # writes carries the context, and foreign handlers are unaffected.
    handler.addFilter(ContextFilter())
    root.addHandler(handler)
    _owned_handlers.append(handler)


def _level(value: str | int | None) -> int:
    if value is None:
        value = os.environ.get(LEVEL_ENV, "INFO")
    if isinstance(value, int):
        return value
    resolved = logging.getLevelName(str(value).upper())
    if isinstance(resolved, str):  # unknown name
        _logger.warning("Unknown log level %r; using INFO", value)
        return logging.INFO
    return resolved


def env_log_file() -> Path | None:
    """``REVIEW_LOG_FILE`` as a path, if the launcher set one."""
    value = os.environ.get(FILE_ENV)
    return Path(value) if value else None


def log_path_for(output: Path) -> Path:
    """The default log file of a run, honouring ``REVIEW_LOG_FILE`` if set."""
    return env_log_file() or Path(output) / LOG_NAME


def _install_excepthooks() -> None:
    """Log exceptions that would otherwise vanish, without suppressing the default."""
    global _excepthooks_installed
    if _excepthooks_installed:
        return
    _excepthooks_installed = True
    previous_sys_hook = sys.excepthook
    previous_thread_hook = threading.excepthook

    def sys_hook(exc_type, exc, traceback):
        logging.getLogger("openauditowl").critical(
            "unhandled_exception thread=main", exc_info=(exc_type, exc, traceback)
        )
        previous_sys_hook(exc_type, exc, traceback)

    def thread_hook(args):
        logging.getLogger("openauditowl").critical(
            "unhandled_exception thread=%s",
            getattr(args.thread, "name", "?"),
            exc_info=(args.exc_type, args.exc_value, args.exc_traceback),
        )
        previous_thread_hook(args)

    sys.excepthook = sys_hook
    threading.excepthook = thread_hook
