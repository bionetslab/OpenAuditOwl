import hashlib
import logging
import shutil
import subprocess
import time
from pathlib import Path

from .findings import now, write_json
from .pdf_tools import extract_text

logger = logging.getLogger(__name__)


def prepare_inputs(pdf: Path, destination: Path, repositories: list[Path], urls: list[str]) -> None:
    pdf = pdf.resolve(strict=True)
    if not pdf.is_file():
        raise ValueError(f"PDF is not a file: {pdf}")
    destination = destination.resolve()
    if destination.exists():
        raise ValueError(f"Input destination already exists: {destination}")
    repositories = [repository.resolve(strict=True) for repository in repositories]
    for repository in repositories:
        if not repository.is_dir():
            raise ValueError(f"Repository is not a directory: {repository}")
        if repository.name == ".git":
            raise ValueError(f"Repository name is reserved: {repository}")
    if any(destination.is_relative_to(repository) for repository in repositories):
        raise ValueError("Input destination cannot be inside a source repository")
    url_names = []
    for url in urls:
        name = url.rstrip("/").rsplit("/", 1)[-1].removesuffix(".git")
        if name in {"", ".", ".."}:
            raise ValueError(f"Cannot derive a repository name from {url}")
        url_names.append(name)
    repo_names = [repository.name for repository in repositories]
    seen: set[str] = set()
    for name in repo_names + url_names:
        if name in seen:
            raise ValueError(f"Duplicate repository name: {name}")
        seen.add(name)
    text = extract_text(pdf)
    destination.mkdir(parents=True)
    try:
        shutil.copy2(pdf, destination / "paper.pdf")
        (destination / "paper_text.txt").write_text(text, encoding="utf-8")
        logger.info("pdf_text_extracted chars=%d output=%s", len(text), destination / "paper_text.txt")
        code = destination / "code"
        code.mkdir()
        for repository, name in zip(repositories, repo_names, strict=True):
            shutil.copytree(repository, code / name, symlinks=True)
            logger.info("repo_copied repo=%s source=%s", name, repository)
        for url, name in zip(urls, url_names, strict=True):
            started = time.monotonic()
            logger.info("repo_cloning url=%s", url)
            subprocess.run(["git", "clone", "--", url, str(code / name)], check=True)
            logger.info("repo_cloned url=%s elapsed=%.1fs", url, time.monotonic() - started)
        write_json(
            destination / "input_manifest.json",
            {
                "prepared_at": now(),
                "pdf_source": str(pdf),
                "repo_sources": [str(repository) for repository in repositories],
                "repo_urls": urls,
                "snapshot": fingerprint(destination),
            },
        )
    except BaseException:
        # The destination did not exist before this call, so remove only our own partial tree.
        shutil.rmtree(destination, ignore_errors=True)
        raise


def fingerprint(paper: Path) -> dict:
    """Hash audit inputs and all released code; exclude git internals, include dirty files."""
    if not (paper / "paper.pdf").is_file() or not (paper / "paper_text.txt").is_file():
        raise ValueError("Inputs require paper.pdf and paper_text.txt; use openauditowl prepare first")
    digest = hashlib.sha256()
    files = [
        p
        for p in paper.iterdir()
        if p.is_file()
        and p.name
        in {
            "paper.pdf",
            "paper_text.txt",
            "supplement.pdf",
            "metadata.txt",
            "code_links.txt",
            "fetch_manifest.json",
            "repo_provenance.json",
        }
    ]
    code = paper / "code"
    if code.is_symlink() and not code.resolve().is_relative_to(paper.resolve()):
        raise ValueError("Input symlink escapes paper folder: code")
    if code.exists():
        files.extend(
            p for p in code.rglob("*") if ".git" not in p.relative_to(code).parts and (p.is_file() or p.is_symlink())
        )
    for path in sorted(files):
        relative = path.relative_to(paper).as_posix()
        if path.is_symlink():
            target = path.resolve()
            if not target.is_relative_to(paper.resolve()):
                raise ValueError(f"Input symlink escapes paper folder: {relative}")
            digest.update(f"symlink:{relative}:{path.readlink()}\0".encode())
        if path.is_file():
            digest.update(f"file:{relative}\0".encode())
            with path.open("rb") as stream:
                for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                    digest.update(chunk)
    revisions = {}
    if code.is_dir():
        for repo in sorted(code.iterdir()):
            if repo.is_dir() and (repo / ".git").exists():
                result = subprocess.run(
                    ["git", "-C", str(repo), "rev-parse", "HEAD"], capture_output=True, text=True, check=False
                )
                if result.returncode == 0:
                    revisions[repo.name] = result.stdout.strip()
                else:
                    logger.warning("git_revision_unavailable repo=%s", repo.name)
    return {"sha256": digest.hexdigest(), "git_revisions": revisions}
