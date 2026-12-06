"""Verification of a union: staging, duplicate folding, report check, escalation."""

from __future__ import annotations

import logging
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Mapping

from ..findings import (
    extract_report,
    merge_escalation,
    validate_union_verification,
    validate_verified,
    write_json,
)
from ..runlog import RunLog, read_json
from .union import (
    Union,
    merge_provenance,
    render_report,
    report_field_differences,
    report_matches,
    report_problem,
)

VERDICT_FIELDS = ("verdict", "reason", "changed", "duplicate_of")

logger = logging.getLogger(__name__)

UNION_INPUT = "verify-input"
ESCALATION_INPUT = "escalation-input"
CANDIDATES = "candidate_duplicates.json"
JUDGED = "findings_judged.json"


def _scratch_name(index: int) -> str:
    return "_audit_code" if index == 1 else f"_audit_code_{index}"


def _link_arm_scratch(directory: Path, arms) -> None:
    """Expose every arm's check scripts read-only, side by side."""
    for index, arm in enumerate(arms, start=1):
        scratch = arm.work / "_audit_code"
        link = directory / _scratch_name(index)
        if scratch.exists() and not link.exists():
            link.symlink_to(scratch.resolve(), target_is_directory=True)


def stage_union_input(union: Union, arms, output: Path) -> Path:
    """Stage everything a union verifier may read, outside its own workspace."""
    directory = output / UNION_INPUT
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    write_json(directory / "findings.json", union.payload)
    write_json(
        directory / CANDIDATES,
        {
            "note": (
                "Advisory only. Clusters were produced by a host heuristic over titles, "
                "claims and line ranges; they are candidates, not decisions. Merge a "
                "cluster only if the evidence really describes one defect, and never "
                "merge across categories."
            ),
            "clusters": union.candidates,
        },
    )
    for index, arm in enumerate(arms, start=1):
        shutil.copy2(arm.work / "audit.md", directory / f"audit-{index}.md")
    _link_arm_scratch(directory, arms)
    logger.info(
        "verify_staged dir=%s findings=%d reports=%d candidates=%d",
        directory,
        len(union.rows),
        len(arms),
        len(union.candidates),
    )
    return directory


def union_links(staged: Path, arms, base_links: Mapping[str, Path]) -> dict[str, Path]:
    links = dict(base_links)
    links["findings.json"] = staged / "findings.json"
    links[CANDIDATES] = staged / CANDIDATES
    for index, _ in enumerate(arms, start=1):
        links[f"audit-{index}.md"] = staged / f"audit-{index}.md"
        scratch = staged / _scratch_name(index)
        if scratch.exists():
            links[_scratch_name(index)] = scratch
    return links


def stage_escalation_input(union_payload: dict, first_pass: dict, arms, output: Path) -> Path:
    directory = output / ESCALATION_INPUT
    if directory.exists():
        shutil.rmtree(directory)
    directory.mkdir(parents=True)
    selected = [row for row in first_pass["findings"] if row["verdict"] != "keep"]
    chosen = {row["id"] for row in selected}
    # Only the contested rows and their own verdicts; the full audit is withheld.
    write_json(
        directory / "findings.json",
        union_payload | {"findings": [row for row in union_payload["findings"] if row["id"] in chosen]},
    )
    write_json(directory / "prior_verdicts.json", first_pass | {"findings": selected})
    _link_arm_scratch(directory, arms)
    logger.info("escalation_staged dir=%s rows=%d", directory, len(selected))
    return directory


def escalation_links(staged: Path, base_links: Mapping[str, Path]) -> dict[str, Path]:
    links = dict(base_links)
    links["findings.json"] = staged / "findings.json"
    links["prior_verdicts.json"] = staged / "prior_verdicts.json"
    for path in sorted(staged.glob("_audit_code*")):
        links[path.name] = path
    return links


def validate_single_verify(work: Path, *, original: dict, feedback=None) -> list[str]:
    """Verification of a single-arm audit: unchanged from the original contract."""
    sidecar = work / "findings_verified.json"
    if not sidecar.exists():
        raise ValueError("verify phase finished without producing findings_verified.json")
    checked = validate_verified(original, read_json(sidecar))
    write_json(sidecar, checked)
    logger.info("verification_validated mode=single findings=%d", len(checked["findings"]))
    return ["findings_verified.json"]


def validate_union_verify(work: Path, *, union: Union, paper: str, log: RunLog, feedback=None) -> list[str]:
    """Validate a multi-arm verification, fold duplicates, and settle the report."""
    sidecar = work / "findings_verified.json"
    if not sidecar.exists():
        raise ValueError("verify phase finished without producing findings_verified.json")
    judged = read_json(sidecar)
    payload, folds = validate_union_verification(union.payload, judged)
    merge_provenance(payload, folds, union.payload)
    write_json(work / JUDGED, judged)
    write_json(sidecar, payload)
    for duplicate, survivor in sorted(folds.items()):
        logger.info("fold_applied duplicate=%s survivor=%s", duplicate, survivor)
    logger.info("verification_validated mode=union findings=%d folds=%d", len(payload["findings"]), len(folds))
    report = ensure_report(work, payload, paper, feedback=feedback)
    # The corrective turn is a fresh agent with write access; the host payload/judged rows are authoritative.
    write_json(work / JUDGED, judged)
    write_json(sidecar, payload)
    log.record("verify", report=report)
    return ["findings_verified.json", "audit.md", JUDGED]


def folds_from(work: Path) -> dict[str, str]:
    path = work / JUDGED
    if not path.exists():
        return {}
    return {row["id"]: row["duplicate_of"] for row in read_json(path).get("findings", []) if row.get("duplicate_of")}


def report_feedback(problem: str, differences: list[str], *, limit: int = 40) -> str:
    """The message handed back to the verifier when its report disagrees."""
    shown = differences[:limit]
    more = len(differences) - len(shown)
    lines = "\n".join(f"- {line}" for line in shown)
    if more > 0:
        lines += f"\n- ... and {more} more differences"
    return (
        "Your `audit.md` does not match `findings_verified.json`, the authoritative sidecar, "
        f"so the host will replace your report unless you fix it ({problem}).\n\n"
        "The exact differences:\n"
        f"{lines}\n\n"
        "Rewrite `audit.md` mechanically from `findings_verified.json`:\n"
        "- one YAML finding fence per row of `findings_verified.json`, and no others — "
        "rows with `duplicate_of` are folded away and must not appear\n"
        "- the fence `id` is the row's `id_local` (the slug without the `<paper>/` prefix)\n"
        "- the fence drops `verdict`, `reason`, `changed`, `duplicate_of`, `sources`, `id_local`\n"
        "- keep every other field exactly as the sidecar has it\n"
        "- do not modify `findings_verified.json`\n\n"
        "Then run `openauditowl check-report audit.md --against findings_verified.json` and fix "
        "every line it prints until it reports OK, then submit with `openauditowl submit`.\n"
    )


def _replace_with_bytes(path: Path, data: bytes) -> None:
    """Atomically replace path with host bytes, breaking any symlink or hard link."""
    if path.exists() and not path.is_symlink() and path.is_file():
        mode = stat.S_IMODE(path.stat().st_mode)
    else:
        umask = os.umask(0)
        os.umask(umask)
        mode = 0o666 & ~umask
    if path.is_symlink():
        path.unlink()
    elif path.is_dir():
        shutil.rmtree(path)
    handle, name = tempfile.mkstemp(dir=path.parent, prefix=f".{path.name}.")
    try:
        os.fchmod(handle, mode)
        with os.fdopen(handle, "wb") as stream:
            stream.write(data)
        os.replace(name, path)
    except BaseException:
        Path(name).unlink(missing_ok=True)
        raise


def ensure_report(work: Path, payload: dict, paper: str, *, feedback=None) -> dict:
    """Accept the verifier's merged report, or make it match the sidecar."""
    report = work / "audit.md"
    if report.is_symlink():
        raise ValueError(f"Expected a report written by the verifier, got a symlink: {report}")
    if not report.exists():
        logger.warning("report_repaired reason=missing path=%s", report)
        _replace_with_bytes(report, render_report(payload).encode("utf-8"))
        if not report_matches(report, payload, paper):  # pragma: no cover - renderer invariant
            raise ValueError("Regenerated report does not reproduce the verified findings")
        return {"source": "missing"}
    problem = report_problem(report, payload, paper)
    if problem is None:
        logger.info("report_accepted path=%s findings=%d", report, len(payload["findings"]))
        return {"source": "accepted"}
    rejected = work / "report.rejected.md"
    archive = report.read_bytes()
    _replace_with_bytes(rejected, archive)
    logger.warning("report_repaired reason=%s path=%s kept=%s", problem, report, rejected)
    if feedback is not None:
        message = report_feedback(problem, report_field_differences(report, payload, paper))
        failed = False
        try:
            feedback(message)
        except Exception as exc:  # noqa: BLE001 - a failed turn must not fail the phase
            failed = True
            logger.warning("report_feedback_failed reason=%s: %s", type(exc).__name__, exc)
        finally:
            # The corrective agent must not rewrite the evidence.
            _replace_with_bytes(rejected, archive)
        if not failed and report.is_file() and not report.is_symlink():
            remaining = report_problem(report, payload, paper)
            if remaining is None:
                logger.info("report_fixed_by_model path=%s findings=%d", report, len(payload["findings"]))
                return {"source": "repaired", "by": "model", "reason": problem}
            logger.warning("report_feedback_insufficient reason=%s remaining=%s", problem, remaining)
    _replace_with_bytes(report, render_report(payload).encode("utf-8"))
    if not report_matches(report, payload, paper):  # pragma: no cover - renderer invariant
        raise ValueError("Regenerated report does not reproduce the verified findings")
    return {"source": "repaired", "by": "host", "reason": problem}


def validate_escalation(work: Path, *, original: dict, first_pass: dict, feedback=None) -> list[str]:
    sidecar = work / "findings_verified.json"
    if not sidecar.exists():
        raise ValueError("escalate phase finished without producing findings_verified.json")
    # Raising here is the contract check; the merged result is applied by the caller.
    merge_escalation(original, first_pass, read_json(sidecar))
    logger.info("escalation_validated findings=%d", len(read_json(sidecar)["findings"]))
    return ["findings_verified.json"]


def read_verified(work: Path) -> dict:
    return read_json(work / "findings_verified.json")


def write_audit_outputs(
    output: Path,
    payload: dict,
    *,
    arms,
    report: Path | None = None,
    source: str = "generated",
) -> dict:
    """Write the run-level ``audit.md`` and the ``findings.json`` it reproduces."""
    target = output / "audit.md"
    if target.is_symlink():
        raise ValueError(f"Expected regular output file, got symlink: {target}")
    if report is not None:
        shutil.copy2(report, target)
    else:
        target.write_text(render_report(payload, arms=[arm.name for arm in arms]), encoding="utf-8")
    derived = extract_report(target, payload.get("audit"))
    # Provenance is host-owned: re-attach it from the payload the report describes.
    origins = {row["id"]: row.get("sources") for row in payload.get("findings", [])}
    for row in derived["findings"]:
        for field in VERDICT_FIELDS:
            row.pop(field, None)
        if origins.get(row["id"]):
            row["sources"] = origins[row["id"]]
    write_json(output / "findings.json", derived)
    logger.info("audit_report_written source=%s findings=%d", source, len(derived["findings"]))
    return derived
