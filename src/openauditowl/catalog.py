"""Deterministic evidence catalog: code map, data catalog, notebook index.

The catalog is written once per run and linked into each phase
workspace so locating evidence is a `cat`, not a re-parse.
"""

from __future__ import annotations

import ast
import csv
import hashlib
import json
import logging
import os
import time
import warnings
from pathlib import Path

MAX_FILES = 400
MAX_SYMBOLS = 40
MAX_CSV_ROWS = 5
MAX_CSV_CELL_CHARS = 80
MAX_HASH_BYTES = 10 * 1024 * 1024
MAX_CATALOG_CHARS = 250_000
CSV_FIELD_LIMIT = 8 * 1024 * 1024
SKIP_DIRS = {
    ".git",
    "__pycache__",
    ".ipynb_checkpoints",
    "node_modules",
    ".venv",
    "venv",
}

logger = logging.getLogger(__name__)
DATA_SUFFIXES = {".csv", ".tsv", ".npy", ".npz", ".h5", ".hdf5"}


def _raise(error: OSError) -> None:
    raise error


def _iter_files(root: Path):
    count = 0
    for dirpath, dirnames, filenames in os.walk(root, onerror=_raise):
        dirnames[:] = sorted(name for name in dirnames if name not in SKIP_DIRS)
        for name in sorted(filenames):
            path = Path(dirpath) / name
            if path.is_symlink():
                continue
            yield path
            count += 1
            if count >= MAX_FILES:
                return


def _sha256(path: Path) -> str:
    try:
        if path.stat().st_size > MAX_HASH_BYTES:
            return "sha256 skipped (large)"
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()
    except OSError:
        return "unreadable"


def _python_symbols(path: Path) -> list[str]:
    try:
        source = path.read_text(encoding="utf-8", errors="replace")
        with warnings.catch_warnings():
            # The audited repo's ``'\d'`` escapes are not this app's problem, and one
            # warning per such line would bury the framework log.
            warnings.simplefilter("ignore", SyntaxWarning)
            tree = ast.parse(source, filename=str(path))
    except (SyntaxError, OSError, ValueError):
        return []
    symbols: list[str] = []
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            symbols.append(f"def {node.name} (line {node.lineno})")
        elif isinstance(node, ast.ClassDef):
            symbols.append(f"class {node.name} (line {node.lineno})")
            for child in node.body:
                if isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef)):
                    symbols.append(f"  def {child.name} (line {child.lineno})")
        if len(symbols) >= MAX_SYMBOLS:
            break
    return symbols[:MAX_SYMBOLS]


def _raise_csv_field_limit() -> None:
    """Allow wide CSV cells without ever failing on the C long range."""
    limit = CSV_FIELD_LIMIT
    while limit > 1024:
        try:
            csv.field_size_limit(limit)
            return
        except OverflowError:  # 32-bit builds: sys.maxsize > C long
            limit //= 2


def _cell(value: str) -> str:
    """One catalogue cell: single line, bounded, so a huge field cannot inflate it."""
    flat = " ".join(value.split())
    return flat if len(flat) <= MAX_CSV_CELL_CHARS else flat[: MAX_CSV_CELL_CHARS - 1] + "…"


def _csv_summary(path: Path) -> str:
    """Header and first rows of a CSV/TSV, bounded in both directions.

    A single cell above the csv module's field limit used to abort the whole run
    while the catalog was being built: the error is a ``csv.Error``, not an
    ``OSError``, so it escaped every guard.
    """
    previous_limit = csv.field_size_limit()
    try:
        _raise_csv_field_limit()
        with path.open(newline="", encoding="utf-8", errors="replace") as stream:
            reader = csv.reader(stream)
            header = next(reader, [])
            rows = [row for _, row in zip(range(MAX_CSV_ROWS), reader)]
    except (OSError, csv.Error):
        return "unreadable"
    finally:
        csv.field_size_limit(previous_limit)
    lines = f"columns ({len(header)}): {', '.join(_cell(cell) for cell in header[:20])}"
    if len(header) > 20:
        lines += f", ... (+{len(header) - 20})"
    for index, row in enumerate(rows, 1):
        lines += f"\nrow {index}: {', '.join(_cell(cell) for cell in row[:12])}"
    try:
        if path.stat().st_size <= MAX_HASH_BYTES:
            with path.open("rb") as stream:
                lines += f"\nlines: {sum(1 for _ in stream)}"
    except OSError:
        pass
    return lines


def _array_summary(path: Path) -> str:
    try:
        import numpy as np
    except ImportError:
        return "numpy unavailable"
    try:
        if path.suffix.lower() == ".npy":
            array = np.load(path, mmap_mode="r", allow_pickle=False)
            return f"shape={array.shape} dtype={array.dtype}"
        data = np.load(path, allow_pickle=False)
        return ", ".join(f"{key}: shape={data[key].shape} dtype={data[key].dtype}" for key in list(data.files)[:10])
    except Exception as exc:  # noqa: BLE001 - corrupt/unsupported file must not abort the catalog
        return f"unreadable ({type(exc).__name__})"


def _h5_summary(path: Path) -> str:
    try:
        import h5py
    except ImportError:
        return "h5py unavailable"
    try:
        with h5py.File(path, "r") as handle:
            items: list[str] = []

            def visit(name: str, obj) -> None:
                if hasattr(obj, "shape") and len(items) < 12:
                    items.append(f"{name}: shape={obj.shape} dtype={obj.dtype}")

            handle.visititems(visit)
            return ", ".join(items) or "no datasets"
    except Exception as exc:  # noqa: BLE001
        return f"unreadable ({type(exc).__name__})"


def _notebook_index(path: Path) -> list[str]:
    try:
        notebook = json.loads(path.read_text(encoding="utf-8", errors="replace"))
    except (OSError, ValueError):
        return []
    cells = notebook.get("cells") if isinstance(notebook, dict) else None
    if not isinstance(cells, list) or not all(isinstance(cell, dict) for cell in cells):
        return []
    lines = [f"{len(cells)} cells"]
    for index, cell in enumerate(cells[:60]):
        source = cell.get("source")
        if isinstance(source, str):
            parts = [source]
        elif isinstance(source, list) and all(isinstance(part, str) for part in source):
            parts = source
        else:
            parts = []
        text = "".join(parts)
        first = next((line.strip() for line in text.splitlines() if line.strip()), "")
        lines.append(f"cell {index} [{cell.get('cell_type', '?')}]: {first[:120]}")
    if len(cells) > 60:
        lines.append(f"... ({len(cells) - 60} more cells)")
    return lines


def build_catalog(paper: Path) -> str:
    """Render the catalog for a prepared paper directory (bounded, deterministic)."""
    code = paper / "code"
    out = [
        "# Evidence catalog",
        "",
        "Generated deterministically; read this before re-parsing the repo.",
        "",
    ]
    py_files: list[Path] = []
    data_files: list[Path] = []
    notebooks: list[Path] = []
    others: list[Path] = []
    if code.is_dir():
        for path in _iter_files(code):
            suffix = path.suffix.lower()
            if suffix == ".py":
                py_files.append(path)
            elif suffix in DATA_SUFFIXES:
                data_files.append(path)
            elif suffix == ".ipynb":
                notebooks.append(path)
            else:
                others.append(path)
    if py_files:
        out.append(f"## Code map ({len(py_files)} Python files)")
        for path in py_files:
            out.append(f"- `{path.relative_to(code)}` ({path.stat().st_size} bytes)")
            for symbol in _python_symbols(path):
                out.append(f"  - {symbol}")
        out.append("")
    if data_files:
        out.append(f"## Data catalog ({len(data_files)} files)")
        for path in data_files:
            out.append(f"- `{path.relative_to(code)}` ({path.stat().st_size} bytes, {_sha256(path)})")
            if path.suffix.lower() in {".csv", ".tsv"}:
                out.extend("  " + line for line in _csv_summary(path).splitlines())
            elif path.suffix.lower() in {".npy", ".npz"}:
                out.append("  " + _array_summary(path))
            else:
                out.append("  " + _h5_summary(path))
        out.append("")
    if notebooks:
        out.append(f"## Notebook index ({len(notebooks)} notebooks)")
        for path in notebooks:
            out.append(f"- `{path.relative_to(code)}`")
            out.extend("  " + line for line in _notebook_index(path))
        out.append("")
    if others:
        out.append(f"## Other files ({len(others)})")
        for path in others[:100]:
            out.append(f"- `{path.relative_to(code)}` ({path.stat().st_size} bytes)")
        out.append("")
    text = "\n".join(out)
    if len(text) > MAX_CATALOG_CHARS:
        text = text[:MAX_CATALOG_CHARS] + f"\n\n... catalog truncated at {MAX_CATALOG_CHARS} characters\n"
    return text


def ensure_catalog(paper: Path, run_root: Path) -> Path | None:
    """Build the catalog once per run; return its path (or None if unbuildable).

    Written via a temp file and ``os.replace`` so a killed build leaves no
    truncated index.
    """
    catalog = run_root / "evidence_catalog.md"
    if catalog.exists():
        logger.info("catalog_reused path=%s", catalog)
        return catalog
    started = time.monotonic()
    try:
        text = build_catalog(paper)
    except OSError:
        logger.warning("catalog_failed reason=unreadable paper=%s", paper)
        return None
    temporary = catalog.with_name(catalog.name + ".tmp")
    try:
        temporary.write_text(text, encoding="utf-8")
        temporary.replace(catalog)
    except OSError as exc:
        logger.warning("catalog_failed reason=%s", exc)
        return None
    logger.info(
        "catalog_built path=%s chars=%d elapsed_ms=%d",
        catalog,
        len(text),
        (time.monotonic() - started) * 1000,
    )
    return catalog
