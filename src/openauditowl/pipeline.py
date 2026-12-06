"""Run-level orchestration of one review: arms -> union -> verify -> escalate."""

from __future__ import annotations

import importlib.metadata
import logging
import os
import platform
import shutil
import socket
import time
from dataclasses import dataclass
from functools import partial
from pathlib import Path

from .catalog import ensure_catalog
from .config import ReviewConfig
from .environment import evidence_links, paper_links, run_sandbox_root
from .findings import merge_escalation, now, tally, write_json
from .logging_setup import log_context
from .phases.audit import ArmResult, arm_names, audits, run_audit_arms
from .phases.runner import PhaseRunner
from .phases.union import Union, report_view
from .phases.union import build as build_union
from .phases.verification import (
    escalation_links,
    folds_from,
    read_verified,
    stage_escalation_input,
    stage_union_input,
    union_links,
    validate_escalation,
    validate_single_verify,
    validate_union_verify,
    write_audit_outputs,
)
from .runlog import RunLog, artifact_hash, identity_for
from .runtime import task_prompt
from .slots import SLOT_DIR_ENV, AgentSlots, job_deadline

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class Review:
    """What a phase needs to know about the run it belongs to."""

    paper: Path
    output: Path
    config: ReviewConfig
    log: RunLog
    arms: list[ArmResult]

    # payload the verifier judges: the single arm's sidecar, or the union
    original: dict
    union: Union | None


def run_review(
    paper: Path,
    output: Path,
    config: ReviewConfig,
    *,
    resume: bool = False,
    audit_only: bool = False,
) -> dict:
    paper, output = paper.resolve(strict=True), output.resolve()
    if output.is_relative_to(paper) or paper.is_relative_to(output):
        raise ValueError("Inputs and output must be separate, non-nested directories")
    if not audit_only and config.verifier_model is None:
        raise ValueError("Full review requires verifier_model; use --audit-only for an audit")

    with log_context(paper=paper.name):
        slots = AgentSlots.from_environment()
        deadline = job_deadline()
        identity = identity_for(paper, config)
        sandbox_root = run_sandbox_root(paper, output)
        _log_run_start(paper, output, config, identity, slots, deadline, sandbox_root)
        started = time.monotonic()
        try:
            status = _run(paper, output, config, identity, slots, deadline, sandbox_root, resume, audit_only)
        except ValueError as exc:
            logger.error("run_refused paper=%s output=%s reason=%s", paper.name, output, exc)
            raise
        except (Exception, KeyboardInterrupt):
            logger.exception("run_failed paper=%s output=%s", paper.name, output)
            raise
        logger.info(
            "run_complete paper=%s status=%s scope=%s elapsed=%.1fs tally=%s",
            paper.name,
            status.get("status"),
            status.get("scope"),
            time.monotonic() - started,
            status.get("tally"),
        )
        return status


def _run(paper, output, config, identity, slots, deadline, sandbox_root, resume, audit_only) -> dict:
    with RunLog.open(output, identity, resume=resume) as log:
        runner = PhaseRunner(
            output=output,
            paper=paper,
            snapshot=identity["input_snapshot"],
            config=config,
            log=log,
            slots=slots,
            deadline=deadline,
            sandbox_root=sandbox_root,
        )
        logger.info("audit_arms_planned arms=%d names=%s", config.audit_arms, ",".join(arm_names(config.audit_arms)))
        arms = run_audit_arms(runner, config, paper, catalog=ensure_catalog(paper, output))
        union = None if len(arms) == 1 else build_union(audits(arms), paper.name)
        review = Review(
            paper=paper,
            output=output,
            config=config,
            log=log,
            arms=arms,
            original=arms[0].payload if union is None else union.payload,
            union=union,
        )
        _publish_audit(review)

        if audit_only:
            log.record("verify", status="skipped", reason="audit-only")
            log.set_run(status="completed", completed_at=now(), scope="audit")
            return log.status

        first = _verify(runner, review)
        final = _escalate(runner, review, first)
        _republish_after_escalation(review, first, final)
        write_json(output / "findings_verified.json", final)
        tally = _tally(final, review.union)
        log.set_run(status="completed", completed_at=now(), scope="full", tally=tally)
        _log_outputs(output)
        logger.info(
            "tally total=%d keep=%d lowered=%d reject=%d cannot_verify=%d raw=%s duplicate=%s",
            tally["total"],
            tally["keep"],
            tally["lowered"],
            tally["reject"],
            tally["cannot_verify"],
            tally.get("raw_total", tally["total"]),
            tally.get("duplicate", 0),
        )
        return log.status


def _republish_after_escalation(review: Review, first: dict, final: dict) -> None:
    """Re-render the report when escalation changed a report-visible field."""
    if report_view(first["findings"]) == report_view(final["findings"]):
        return
    report = review.output / "audit.md"
    if report.exists():
        archived = review.output / "escalate" / "audit.pre-escalation.md"
        archived.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(report, archived)
    write_audit_outputs(review.output, final, arms=review.arms, source="escalation")
    review.log.record("escalate", report={"source": "rendered", "reason": "escalation"})
    logger.info("audit_report_rerendered reason=escalation findings=%d", len(final["findings"]))


def _verify(runner: PhaseRunner, review: Review) -> dict:
    if not review.original["findings"]:
        # no LLM is needed to verify an explicitly empty audit
        review.log.record("verify", status="skipped", reason="zero findings")
        return review.original | {"generated_at": now()}

    if review.union is None:
        links = paper_links(review.paper) | evidence_links(review.arms[0].work)
        prompt = task_prompt("verify", review.paper.name, review.config.vision)
        validator = partial(validate_single_verify, original=review.original)
    else:
        staged = stage_union_input(review.union, audits(review.arms), review.output)
        links = union_links(staged, audits(review.arms), paper_links(review.paper))
        prompt = task_prompt("verify", review.paper.name, review.config.vision, arms=len(review.arms))
        validator = partial(validate_union_verify, union=review.union, paper=review.paper.name, log=review.log)

    logger.info(
        "verify_handoff mode=%s findings=%d",
        "union" if review.union is not None else "single",
        len(review.original["findings"]),
    )
    result = runner.run(
        "verify",
        kind="verify",
        model=review.config.verifier_model,
        prompt=prompt,
        links=links,
        validator=validator,
        inputs=_evidence_digest(review.arms),
        arms=len(review.arms),
    )
    if review.union is not None:
        review.union.folds = folds_from(result.work)
        review.union.write(review.output / "union.json")
        write_audit_outputs(
            review.output,
            read_verified(result.work),
            arms=review.arms,
            report=result.work / "audit.md",
            source="verifier",
        )
    else:
        # the single arm's report is the deliverable, unchanged by verification
        review.log.record("verify", report={"source": "audit"})
    return read_verified(result.work)


def _escalate(runner: PhaseRunner, review: Review, first: dict) -> dict:
    if review.config.escalation_model is None:
        return first
    selected = [row for row in first["findings"] if row["verdict"] != "keep"]
    if not selected:
        review.log.record("escalate", status="skipped", reason="all findings kept")
        return first
    staged = stage_escalation_input(review.original, first, audits(review.arms), review.output)
    logger.info("escalation_handoff selected=%d staged=%s", len(selected), staged)
    result = runner.run(
        "escalate",
        kind="escalate",
        model=review.config.escalation_model,
        prompt=task_prompt("escalate", review.paper.name, review.config.vision, arms=len(review.arms)),
        links=escalation_links(staged, paper_links(review.paper)),
        validator=partial(validate_escalation, original=review.original, first_pass=first),
        inputs=_evidence_digest(
            review.arms,
            {"verify/findings_verified.json": review.output / "verify" / "work" / "findings_verified.json"},
        ),
        arms=len(review.arms),
    )
    return merge_escalation(review.original, first, read_verified(result.work))


def _publish_audit(review: Review) -> None:
    """Publish the audit outputs as soon as the arms are done."""
    if review.union is not None:
        review.union.write(review.output / "union.json")
        for index, arm in enumerate(review.arms, start=1):
            target = review.output / f"audit-{index}.md"
            if target.is_symlink():
                raise ValueError(f"Expected regular output file, got symlink: {target}")
            shutil.copy2(arm.work / "audit.md", target)
    write_audit_outputs(
        review.output,
        review.original,
        arms=review.arms,
        report=review.arms[0].work / "audit.md" if review.union is None else None,
        source="arm" if review.union is None else "generated",
    )


def _evidence_digest(arms, upstream: dict[str, Path] | None = None) -> dict[str, str]:
    """Fingerprint everything a downstream phase consumes from its upstream ones."""
    digest = {f"{arm.name}/findings.json": artifact_hash(arm.work / "findings.json") for arm in arms}
    for name, path in (upstream or {}).items():
        if path.exists():
            digest[name] = artifact_hash(path)
    return digest


def _log_run_start(paper, output, config, identity, slots, deadline, sandbox_root) -> None:
    """One block that answers "which run is this" before anything can fail."""
    snapshot = identity["input_snapshot"]
    logger.info("run_start paper=%s output=%s", paper.name, output)
    logger.info(
        "run_start models audit=%s verifier=%s escalation=%s",
        config.audit_model.model_name,
        config.verifier_model.model_name if config.verifier_model else None,
        config.escalation_model.model_name if config.escalation_model else None,
    )
    logger.info(
        "run_start config arms=%d vision=%s steps=%d cost_limit=%.0f wall=%ds command_timeout=%ds",
        config.audit_arms,
        config.vision,
        config.limits.step_limit,
        config.limits.cost_limit,
        config.limits.wall_time_limit_seconds,
        config.command_timeout,
    )
    logger.info(
        "run_start method sha256=%s inputs=%s",
        identity["method_sha256"][:12],
        snapshot["sha256"][:12],
    )
    for repo, revision in sorted(snapshot.get("git_revisions", {}).items()):
        logger.info("run_start input_repo name=%s head=%s", repo, revision)
    logger.info(
        "run_start host hostname=%s pid=%d python=%s version=%s platform=%s",
        socket.gethostname(),
        os.getpid(),
        platform.python_version(),
        _version(),
        platform.platform(terse=True),
    )
    logger.info(
        "run_start slurm job=%s node=%s partition=%s",
        os.environ.get("SLURM_JOB_ID"),
        os.environ.get("SLURMD_NODENAME") or os.environ.get("SLURM_NODELIST"),
        os.environ.get("SLURM_JOB_PARTITION"),
    )
    logger.info(
        "run_start slots dir=%s limit=%d configured=%s writable=%s",
        slots.directory,
        slots.limit,
        slots.enabled,
        _writable(slots.directory),
    )
    logger.info(
        "run_start deadline at=%s remaining=%s",
        _deadline_iso(deadline),
        f"{int(deadline - time.time())}s" if deadline else "none",
    )
    logger.info("run_start sandbox=%s slot_env=%s", sandbox_root, os.environ.get(SLOT_DIR_ENV))


def _log_outputs(output: Path) -> None:
    names = sorted(
        path.name
        for path in output.iterdir()
        if path.is_file() and path.suffix in {".md", ".json"} and path.name != "run.json"
    )
    logger.info("outputs_written dir=%s files=%s", output, ",".join(names))


def _version() -> str:
    try:
        return importlib.metadata.version("openauditowl")
    except importlib.metadata.PackageNotFoundError:  # pragma: no cover - source checkout
        return "unknown"


def _writable(path: Path | None) -> bool:
    return bool(path and os.access(path, os.W_OK))


def _deadline_iso(deadline: float | None) -> str | None:
    if deadline is None:
        return None
    return time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime(deadline))


def _tally(payload: dict, union: Union | None) -> dict:
    result = tally(payload)
    if union is not None:
        result |= {"raw_total": union.counts["raw"], "duplicate": len(union.folds)}
    return result
