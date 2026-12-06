"""Durable execution of one agent phase: archive, wait, run, validate, record."""

from __future__ import annotations

import logging
import time
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Mapping

from ..config import Limits, ReviewConfig
from ..environment import AgentSandbox
from ..findings import now
from ..inputs import fingerprint
from ..logging_setup import log_context
from ..runlog import (
    COMPLETED,
    FAILED,
    RUNNING,
    WAITING,
    RunLog,
    artifact_hash,
    inputs_digest,
    scratch_hash,
)
from ..runtime import artifacts_for, run_feedback_turn, run_phase
from ..slots import AgentSlots

logger = logging.getLogger(__name__)

MIN_PHASE_SECONDS = 300
FOLLOWUP_TURNS = 1
FOLLOWUP_STEP_LIMIT = 40
FOLLOWUP_WALL_SECONDS = 900
SCRATCH_DIRS = {"audit": "_audit_code", "verify": "_verifier_code", "escalate": "_verifier_code"}


class DeadlineExceeded(RuntimeError):
    """The job deadline leaves no room to start (or finish) this phase."""


Validator = Callable[..., list[str]]


@dataclass
class PhaseResult:
    phase: str
    work: Path
    stats: dict = field(default_factory=dict)
    reused: bool = False


class PhaseRunner:
    """Runs phases one agent at a time, behind the job's agent-slot pool."""

    def __init__(
        self,
        *,
        output: Path,
        paper: Path,
        snapshot: dict,
        config: ReviewConfig,
        log: RunLog,
        slots: AgentSlots,
        deadline: float | None = None,
        sandbox_root: Path | None = None,
    ) -> None:
        self.output = output
        self.paper = paper
        self.snapshot = snapshot
        self.config = config
        self.log = log
        self.slots = slots
        self.deadline = deadline
        self.sandbox_root = sandbox_root

    def run(
        self,
        phase: str,
        *,
        kind: str,
        model,
        prompt: str,
        links: Mapping[str, Path],
        validator: Validator,
        arms: int,
        inputs: Mapping[str, str] | None = None,
    ) -> PhaseResult:
        with log_context(phase=phase):
            return self._run(
                phase,
                kind=kind,
                model=model,
                prompt=prompt,
                links=links,
                validator=validator,
                arms=arms,
                inputs=inputs,
            )

    def _run(
        self,
        phase: str,
        *,
        kind: str,
        model,
        prompt: str,
        links: Mapping[str, Path],
        validator: Validator,
        arms: int,
        inputs: Mapping[str, str] | None,
    ) -> PhaseResult:
        started = time.monotonic()
        digest = inputs_digest(inputs or {})
        directory = self.output / phase
        work = directory / "work"
        previous = self.log.phase(phase)
        if previous.get("status") == COMPLETED:
            self._assert_unchanged(phase, work, previous)
            if previous.get("inputs") == digest:
                logger.info("phase_reused phase=%s reason=inputs_and_artifacts_match", phase)
                return PhaseResult(phase, work, reused=True)
            logger.info("phase_invalidated phase=%s reason=inputs_changed", phase)
        self._check_deadline()
        self._archive(directory, phase)
        self.log.record(
            phase,
            status=WAITING,
            started_at=now(),
            inputs=digest,
            error=None,
            artifacts=None,
            completed_at=None,
            report=None,
            recovered_from=None,
        )
        try:
            with self.slots.lease(f"paper={self.paper.name} phase={phase}", deadline=self.deadline) as lease:
                started_record = {"status": RUNNING, "acquired_at": now()}
                if lease.slot >= 0:  # no slot number without a pool
                    started_record["slot"] = lease.slot
                self.log.record(phase, **started_record)
                context = {"slot": lease.slot} if lease.slot >= 0 else {}
                with log_context(**context):
                    logger.info(
                        "phase_start phase=%s kind=%s model=%s arms=%d",
                        phase,
                        kind,
                        model.model_name,
                        arms,
                    )
                    sandbox = AgentSandbox.for_phase(phase, self.sandbox_root)
                    sandbox.prepare()
                    logger.info(
                        "sandbox_ready phase=%s private=%s root=%s",
                        phase,
                        sandbox.private,
                        sandbox.root,
                    )
                    limits = self._limits()
                    logger.debug("phase_limits phase=%s limits=%s", phase, limits.model_dump())
                    stats = run_phase(
                        self.config,
                        phase=phase,
                        kind=kind,
                        model=model,
                        directory=directory,
                        prompt=prompt,
                        links=dict(links),
                        sandbox=sandbox,
                        arms=arms,
                        limits=limits,
                    )
                    feedback, followup = self._feedback(
                        phase=phase,
                        kind=kind,
                        model=model,
                        directory=directory,
                        links=dict(links),
                        sandbox=sandbox,
                        arms=arms,
                        limits=limits,
                    )
                    outputs = validator(work, feedback=feedback)
                    if followup["turns"]:
                        stats["model_calls"] += followup["model_calls"]
                        stats["cost"] += followup["cost"]
                        stats["followup_turns"] = followup["turns"]
                        logger.info(
                            "phase_followup phase=%s turns=%d calls=%d cost=%.4f",
                            phase,
                            followup["turns"],
                            followup["model_calls"],
                            followup["cost"],
                        )
                    logger.info("phase_validated phase=%s artifacts=%s", phase, ",".join(outputs))
                    if fingerprint(self.paper) != self.snapshot:
                        raise ValueError("Paper/code inputs changed during execution")
                    hashes = self._hashes(work, outputs, kind)
                    logger.debug("artifact_hashes phase=%s hashes=%s", phase, hashes)
                    self.log.record(
                        phase,
                        status=COMPLETED,
                        completed_at=now(),
                        **stats,
                        artifacts=hashes,
                        sandbox="private" if sandbox.private else "shared",
                    )
                    logger.info(
                        "phase_complete phase=%s calls=%d cost=%.4f elapsed=%.1fs artifacts=%d slot=%s",
                        phase,
                        stats["model_calls"],
                        stats["cost"],
                        time.monotonic() - started,
                        len(hashes),
                        lease.slot if lease.slot >= 0 else "-",
                    )
        except (Exception, KeyboardInterrupt) as exc:
            logger.exception("phase_failed phase=%s elapsed=%.1fs", phase, time.monotonic() - started)
            self.log.record(phase, status=FAILED, error=f"{type(exc).__name__}: {exc}")
            self.log.set_run(status=FAILED)
            raise
        if stats.get("recovered_from"):
            logger.warning(
                "phase_recovered phase=%s from=%s (the artifacts validated)",
                phase,
                stats["recovered_from"],
            )
        return PhaseResult(phase, work, stats=stats)

    def _feedback(self, *, phase, kind, model, directory, links, sandbox, arms, limits):
        budget = {"turns": 0, "model_calls": 0, "cost": 0.0}
        wall = min(FOLLOWUP_WALL_SECONDS, limits.wall_time_limit_seconds)
        if self.deadline is not None:  # never spend the tail the teardown needs
            wall = max(60, min(wall, int(self.deadline - time.time()) - 60))
        followup_limits = limits.model_copy(update={"step_limit": FOLLOWUP_STEP_LIMIT, "wall_time_limit_seconds": wall})

        def feedback(message: str) -> None:
            if budget["turns"] >= FOLLOWUP_TURNS:
                logger.warning("feedback_ignored phase=%s reason=turn_budget", phase)
                return
            budget["turns"] += 1
            result = run_feedback_turn(
                self.config,
                phase=phase,
                model=model,
                directory=directory,
                links=links,
                sandbox=sandbox,
                artifacts=artifacts_for(kind, arms),
                arms=arms,
                limits=followup_limits,
                message=message,
                turn=budget["turns"],
            )
            budget["model_calls"] += result["model_calls"]
            budget["cost"] += result["cost"]

        return feedback, budget

    def _assert_unchanged(self, phase: str, work: Path, previous: dict) -> None:
        for name, expected in (previous.get("artifacts") or {}).items():
            try:
                actual = scratch_hash(work / name)
            except OSError:
                actual = None  # a deleted/unreadable artifact is a changed one
            if actual != expected:
                logger.error("artifact_changed phase=%s name=%s", phase, name)
                raise ValueError(f"Completed {phase} artifact changed: {name}")

    def _archive(self, directory: Path, phase: str) -> None:
        if not directory.exists():
            return
        archive = self.output / "attempts"
        archive.mkdir(exist_ok=True)
        target = archive / f"{phase}-{uuid.uuid4().hex[:8]}"
        directory.rename(target)
        logger.info("attempt_archived phase=%s path=%s", phase, target)

    def _hashes(self, work: Path, outputs: list[str], kind: str) -> dict[str, str]:
        hashes = {name: artifact_hash(work / name) for name in outputs}
        scratch = work / SCRATCH_DIRS.get(kind, "_audit_code")
        if scratch.exists() and not scratch.is_symlink():
            for path in sorted(scratch.rglob("*")):
                if path.is_file() or path.is_symlink():
                    hashes[str(path.relative_to(work))] = scratch_hash(path)
        return hashes

    def _check_deadline(self) -> None:
        if self.deadline is None:
            return
        remaining = int(self.deadline - time.time())
        logger.debug("deadline_check remaining=%ds minimum=%ds", remaining, MIN_PHASE_SECONDS)
        if remaining < MIN_PHASE_SECONDS:
            raise DeadlineExceeded(f"Only {remaining}s of job time left; a phase needs {MIN_PHASE_SECONDS}s")

    def _limits(self) -> Limits:
        if self.deadline is None:
            return self.config.limits
        remaining = max(MIN_PHASE_SECONDS, int(self.deadline - time.time()))
        wall = min(self.config.limits.wall_time_limit_seconds, remaining)
        logger.info(
            "phase_limits_wall configured=%ds remaining=%ds applied=%ds",
            self.config.limits.wall_time_limit_seconds,
            remaining,
            wall,
        )
        return self.config.limits.model_copy(update={"wall_time_limit_seconds": wall})
