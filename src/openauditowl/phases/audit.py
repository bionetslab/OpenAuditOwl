"""Audit Phase with multiple arms."""

from __future__ import annotations

import logging
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from ..config import ReviewConfig
from ..environment import paper_links
from ..findings import empty_audit_signal, extract_report, validate_report, write_json
from ..logging_setup import log_context
from ..runlog import artifact_hash, read_json
from ..runtime import task_prompt
from .runner import PhaseRunner
from .union import ArmAudit

logger = logging.getLogger(__name__)

ARM_LIMIT = 8
FIRST_ARM = "audit"


def arm_names(count: int) -> tuple[str, ...]:
    if count < 1:
        raise ValueError("A review needs at least one audit arm")
    return (FIRST_ARM,) + tuple(f"{FIRST_ARM}{index}" for index in range(2, count + 1))


@dataclass
class ArmResult:
    """One completed audit arm: its phase name, workspace and sidecar."""

    name: str
    work: Path
    payload: dict


def run_audit_arms(
    runner: PhaseRunner,
    config: ReviewConfig,
    paper: Path,
    *,
    catalog: Path | None = None,
) -> list[ArmResult]:
    """Run every arm in parallel and return the ones that completed."""
    names = arm_names(config.audit_arms)
    prompt = task_prompt("audit", paper.name, config.vision)
    links = paper_links(paper)
    if catalog is not None:
        links["evidence_catalog.md"] = catalog

    completed: dict[str, ArmResult] = {}
    failures: dict[str, BaseException] = {}
    with ThreadPoolExecutor(max_workers=len(names), thread_name_prefix="audit-arm") as pool:
        futures = {pool.submit(_run_arm, runner, name, config, prompt, links, paper.name): name for name in names}
        for future in as_completed(futures):
            name = futures[future]
            try:
                completed[name] = future.result()
            except (Exception, KeyboardInterrupt) as exc:
                logger.exception("arm_failed arm=%s", name)
                failures[name] = exc
    if not completed:
        raise failures[sorted(failures)[0]]
    for name in failures:
        logger.warning("arm_failed_tolerated arm=%s completed=%d", name, len(completed))
    logger.info(
        "arms_collected planned=%d completed=%d names=%s",
        len(names),
        len(completed),
        ",".join(name for name in names if name in completed),
    )
    return [completed[name] for name in names if name in completed]


def _run_arm(
    runner: PhaseRunner,
    name: str,
    config: ReviewConfig,
    prompt: str,
    links: dict[str, Path],
    paper_name: str,
) -> ArmResult:
    # Threads do not inherit the caller's contextvars: set what this arm needs.
    with log_context(paper=paper_name, phase=name):
        result = runner.run(
            name,
            kind="audit",
            model=config.audit_model,
            prompt=prompt,
            links=links,
            validator=partial(validate_audit, paper_name=paper_name),
            arms=config.audit_arms,
        )
        payload = read_json(result.work / "findings.json")
        logger.info("arm_complete arm=%s findings=%d", name, len(payload.get("findings", [])))
        return ArmResult(name=name, work=result.work, payload=payload)


def validate_audit(work: Path, *, paper_name: str, feedback=None) -> list[str]:
    """An arm's contract: a valid report that reproduces its own sidecar."""
    report = work / "audit.md"
    if not report.exists():
        raise ValueError("audit phase finished without producing audit.md")
    artifact_hash(report)
    validate_report(report)
    payload = extract_report(report, paper_name)
    if not payload["findings"]:
        signal = empty_audit_signal(report.read_text(encoding="utf-8"))
        if signal is None:
            raise ValueError("An empty audit must state 'No findings identified' or carry an all-zero scoreboard")
        logger.info("empty_audit signal=%s", signal)
    # The runner derives the authoritative sidecar even if the agent wrote its own.
    write_json(work / "findings.json", payload)
    return ["audit.md", "findings.json"]


def audits(arms: list[ArmResult]) -> list[ArmAudit]:
    return [ArmAudit(name=arm.name, work=arm.work, payload=arm.payload) for arm in arms]
