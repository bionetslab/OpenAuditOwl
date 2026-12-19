"""Strict extraction and verification contracts for AuditOwl-compatible sidecars."""

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, model_validator

Grade = Literal["low", "medium", "high"]
RANK = {"low": 0, "medium": 1, "high": 2}
FENCE = re.compile(r"^```(?:yaml\s+finding|finding)\s*\n(.*?)\n```\s*$", re.M | re.S)
# Fields the host owns and re-attaches after validation: the verifier may copy,
# drop or forge them, and none of that changes the contract.
HOST_OWNED = ("sources",)
DUPLICATE_FIELD = "duplicate_of"


class ValidatorPass(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid")
    quote_match: bool
    control_flow: bool
    condition_satisfiable: bool


class Finding(BaseModel):
    model_config = ConfigDict(extra="allow", strict=True)
    id: str = Field(min_length=1)
    category: Literal["missing", "bug", "difference", "methodology"]
    topic: str = Field(min_length=1)
    title: str = Field(min_length=1)
    severity: Grade
    confidence: Grade
    status: Literal["finding", "question"]
    file: str = Field(min_length=1)
    quote: str = Field(min_length=1)
    claim: str = Field(min_length=1)
    concern: str = Field(min_length=1)
    resolution: str = Field(min_length=1)
    line_start: int | None = Field(default=None, ge=1)
    line_end: int | None = Field(default=None, ge=1)
    cross_refs: list[str] = Field(default_factory=list)
    validator_pass: ValidatorPass | None = None
    paper_ref: str | None = None
    csv_row: int | None = Field(default=None, ge=0)
    url_retrieved_at: str | None = None

    @model_validator(mode="after")
    def evidence_contract(self) -> "Finding":
        if self.file.startswith(("https://", "http://")):
            if not self.url_retrieved_at:
                raise ValueError("URL evidence requires url_retrieved_at")
            datetime.fromisoformat(self.url_retrieved_at.replace("Z", "+00:00"))
        elif self.file.endswith(".pdf"):
            if not self.paper_ref:
                raise ValueError("PDF evidence requires paper_ref")
        elif self.file.startswith("out/") and self.file.endswith(".csv"):
            if self.csv_row is None:
                raise ValueError("CSV evidence requires csv_row")
        elif self.line_start is None or self.line_end is None:
            raise ValueError("Code evidence requires line_start and line_end")
        if self.line_start and self.line_end and self.line_start > self.line_end:
            raise ValueError("line_start exceeds line_end")
        if self.status == "finding" and (
            self.validator_pass is None or not all(self.validator_pass.model_dump().values())
        ):
            raise ValueError("Findings require all three validator checks to pass")
        return self


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


def write_json(path: Path, payload: dict) -> None:
    """Publish atomically so a killed process cannot leave truncated success records."""
    if path.is_symlink():
        raise ValueError(f"Refusing to replace symlink: {path}")
    temporary = path.with_name(path.name + ".tmp")
    if temporary.is_symlink():
        raise ValueError(f"Refusing temporary symlink: {temporary}")
    temporary.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    temporary.replace(path)


def extract_report(path: Path, audit_name: str | None = None) -> dict:
    text = path.read_text(encoding="utf-8")
    matches = list(FENCE.finditer(text))
    # A misspelled/unclosed finding fence must not silently become a clean audit.
    starts = re.findall(r"^[ \t]*```[^\n]*\bfindings?\b[^\n]*$", text, re.M | re.I)
    if len(starts) != len(matches):
        raise ValueError("Malformed or unclosed finding fence")
    findings, seen = [], set()
    name = audit_name or path.parent.name or path.stem
    for match in matches:
        try:
            raw = yaml.safe_load(match.group(1))
        except yaml.YAMLError as exc:
            raise ValueError(f"Unreadable finding YAML: {exc}") from exc
        finding = Finding.model_validate(raw).model_dump(exclude_none=True)
        finding.pop("tags", None)
        local_id = finding["id"]
        if not re.fullmatch(r"[a-z0-9]+(?:-[a-z0-9]+)*", local_id) or len(local_id) > 40:
            raise ValueError(f"Finding ID must be a kebab-case slug of at most 40 characters: {local_id}")
        if local_id in seen:
            raise ValueError(f"Duplicate finding ID: {local_id}")
        seen.add(local_id)
        finding.update(
            id=f"{name}/{local_id}",
            id_local=local_id,
            audit=name,
            audit_md_line=text[: match.start()].count("\n") + 1,
        )
        finding.setdefault("line_start", None)
        finding.setdefault("line_end", None)
        findings.append(finding)
    return {
        "schema_version": "1",
        "audit": name,
        "audit_md": str(path),
        "generated_at": now(),
        "findings": findings,
    }


REPORT_SCAFFOLD = """# Audit — <paper>

## Traceability
| Paper artefact | Repo location | Computed value | Matches paper | Status |
|---|---|---|---|---|
|  |  |  |  |  |

## Findings
<!-- One ```finding YAML block per finding (see findings_schema.md), ordered by severity. -->

## missing

## bug

## difference

## methodology

## Scoreboard
| Category | # findings | Max severity | Note |
|---|---|---|---|
| missing | 0 | - | |
| bug | 0 | - | |
| difference | 0 | - | |
| methodology | 0 | - | |

## Top take-aways
<!-- At most six, ranked by severity x confidence. -->
-

## Items that genuinely look fine
-

## Open questions for the authors
-
"""


def report_scaffold() -> str:
    """Skeleton with every heading/section ``validate_report`` requires."""
    return REPORT_SCAFFOLD


CATEGORIES = ("missing", "bug", "difference", "methodology")
ZERO_SCOREBOARD = re.compile(rf"^\|\s*({'|'.join(CATEGORIES)})\s*\|\s*0\s*\|", re.M)


def empty_audit_signal(text: str) -> str | None:
    """How a zero-finding audit declares itself: the phrase, or a zero scoreboard."""
    if "no findings identified" in text.lower():
        return "phrase"
    seen = {match.group(1) for match in ZERO_SCOREBOARD.finditer(text)}
    return "scoreboard" if seen == set(CATEGORIES) else None


def validate_report(path: Path) -> None:
    text = path.read_text(encoding="utf-8")
    for category in CATEGORIES:
        if not re.search(rf"^##[ \t]+{category}[ \t]*$", text, re.M):
            raise ValueError(f"Missing report heading: ## {category}")
    sections = [
        *re.findall(r"^##[ \t]+(.+?)[ \t]*$", text, re.M),
        *re.findall(r"^\*\*(.+?)\*\*", text, re.M),
    ]
    sections = [section.lower() for section in sections]
    for label in (
        "traceability",
        "scoreboard",
        "Top take-aways",
        "Items that genuinely look fine",
        "Open questions for the authors",
    ):
        if not any(label.lower() in section for section in sections):
            raise ValueError(f"Missing report section: {label}")


def _resolve_folds(rows: list[dict], folds: dict[str, str]) -> dict[str, str]:
    """Resolve ``duplicate_of`` to full row ids, flattening chains.

    A verifier occasionally names the target by its local slug (``foo``) instead of
    the namespaced id (``1234/foo``), or chains A -> B -> C. Both are unambiguous
    against the rows, so the host resolves them instead of failing the whole paper
    over a naming choice. Cycles and unknown targets still raise.
    """
    by_id = {row["id"]: row for row in rows}
    by_local: dict[str, list[str]] = {}
    for row in rows:
        local = row.get("id_local") or row["id"].rsplit("/", 1)[-1]
        by_local.setdefault(local, []).append(row["id"])

    def resolve(target: str) -> str:
        if target in by_id:
            return target
        matches = by_local.get(target) or []
        if len(matches) == 1:
            return matches[0]
        raise ValueError(f"Duplicate target {target!r} is not a finding of this review")

    resolved: dict[str, str] = {}
    for source, target in folds.items():
        current = resolve(target)
        seen = {source}
        while current in folds:
            if current in seen:
                raise ValueError(f"Duplicate chain from {source} loops back to {current}")
            seen.add(current)
            current = resolve(folds[current])
        resolved[source] = current
    return resolved


def _canonical(row: dict | Finding) -> dict:
    """Schema-normalised view of one finding, for field comparison.

    ``Finding`` fills in every default (``cross_refs: []``) and explicit nulls are
    dropped, so "absent" and "present as null" compare equal. Models rewrite the
    JSON on the way through — dropping a null ``line_start`` or an empty
    ``cross_refs`` — and that is a formatting difference, not a changed finding.
    """
    model = row if isinstance(row, Finding) else Finding.model_validate(row)
    return {key: value for key, value in model.model_dump().items() if value is not None}


def _immutable_differences(before: dict, after: Finding, *, ignore: set[str]) -> list[str]:
    """Fields the verifier may not touch, reported as removed/changed/added."""
    expected, actual = _canonical(before), _canonical(after)
    return (
        [f"removed {key}" for key in sorted(set(expected) - set(actual) - ignore)]
        + [f"changed {key}" for key in sorted((set(expected) & set(actual)) - ignore) if expected[key] != actual[key]]
        + [f"added {key}" for key in sorted(set(actual) - set(expected) - ignore)]
    )


def validate_verified(original: dict, verified: dict, *, allow_folds: bool = False) -> dict:
    """Preserve every finding; only allow documented reductions in the first pass.

    With ``allow_folds`` a row may additionally declare ``duplicate_of: <id>``
    (and must then be a ``reject``). Such a row is accounted for but is not part
    of the returned payload: the host folds it into the survivor it names. That
    is how a multi-arm review drops the same defect reported by two audits while
    still proving every original row was judged.
    """
    if not isinstance(verified, dict) or not isinstance(verified.get("findings"), list):
        raise ValueError("Verifier output must be an object with a findings list")
    baseline = {item["id"]: item for item in original["findings"]}
    if len(baseline) != len(original["findings"]):
        raise ValueError("Original findings contain duplicate IDs")
    rows = verified["findings"]
    ids = [item.get("id") for item in rows]
    if len(ids) != len(set(ids)):
        raise ValueError("Verifier must preserve every original ID exactly once")
    folds = {item["id"]: item[DUPLICATE_FIELD] for item in rows if item.get(DUPLICATE_FIELD)}
    if folds and not allow_folds:
        raise ValueError("Duplicate folding is not allowed in this phase")
    if set(ids) != baseline.keys():
        raise ValueError("Verifier must preserve every original ID exactly once")
    if folds:
        folds = _resolve_folds(rows, folds)
        for item in rows:
            if item["id"] in folds:
                item[DUPLICATE_FIELD] = folds[item["id"]]
    survivors = {item["id"] for item in rows if item["id"] not in folds}
    for identifier, target in folds.items():
        if target == identifier or target not in survivors:
            raise ValueError(f"Duplicate {identifier} must name another surviving finding")
    allowed_changes = {"verdict", "reason", "changed", "severity", "confidence", "status"}
    if allow_folds:
        allowed_changes.add(DUPLICATE_FIELD)
    for item in rows:
        model = Finding.model_validate(item)
        before = baseline[item["id"]]
        verdict = item.get("verdict")
        if verdict not in {"keep", "lowered", "reject"}:
            raise ValueError(f"Invalid verdict for {item['id']}")
        if any(not isinstance(item.get(key), str) or not item[key].strip() for key in ("reason", "changed")):
            raise ValueError("Verdicts require non-empty reason and changed strings")
        differences = _immutable_differences(before, model, ignore=allowed_changes | set(HOST_OWNED))
        if differences:
            detail = ", ".join(differences[:6]) + (", ..." if len(differences) > 6 else "")
            raise ValueError(f"Verifier changed immutable finding fields: {item['id']} ({detail})")
        changes = [key for key in ("severity", "confidence", "status") if item[key] != before[key]]
        if verdict != "lowered" and changes:
            raise ValueError("Only lowered verdicts may change grades/status")
        if verdict == "keep" and item["changed"] != "nothing":
            raise ValueError("Kept finding must say changed: nothing")
        if verdict == "lowered":
            if not changes:
                raise ValueError("Lowered verdict must reduce severity, confidence, or status")
            if any(RANK[item[k]] > RANK[before[k]] for k in ("severity", "confidence")):
                raise ValueError("Verifier cannot increase grades")
            if before["status"] == "question" and item["status"] == "finding":
                raise ValueError("Verifier cannot promote questions")
    if folds and any(item["verdict"] != "reject" for item in rows if item["id"] in folds):
        raise ValueError("A duplicate must be rejected")
    kept = [item for item in rows if item["id"] not in folds]
    for item in kept:
        for field in HOST_OWNED:
            item.pop(field, None)
            if field in baseline[item["id"]]:
                item[field] = baseline[item["id"]][field]
    # Envelope metadata comes from the host, never from the model.
    return original | {"generated_at": now(), "findings": kept}


def validate_union_verification(original: dict, verified: dict) -> tuple[dict, dict[str, str]]:
    """Validate a multi-arm verification and return the surviving payload + fold map."""
    payload = validate_verified(original, verified, allow_folds=True)
    folds = {item["id"]: item[DUPLICATE_FIELD] for item in verified["findings"] if item.get(DUPLICATE_FIELD)}
    return payload, folds


def merge_escalation(original: dict, first_pass: dict, escalated: dict) -> dict:
    selected = {item["id"] for item in first_pass["findings"] if item["verdict"] != "keep"}
    subset = original | {"findings": [item for item in original["findings"] if item["id"] in selected]}
    checked = validate_verified(subset, escalated)
    # Host-owned fields come from the first pass, not the union baseline: the first pass
    # already merged the sources of folded duplicates into each survivor.
    first_rows = {item["id"]: item for item in first_pass["findings"]}
    for item in checked["findings"]:
        for field in HOST_OWNED:
            item.pop(field, None)
            if field in first_rows[item["id"]]:
                item[field] = first_rows[item["id"]][field]
    replacements = {item["id"]: item for item in checked["findings"]}
    return original | {
        "generated_at": now(),
        "findings": [replacements.get(item["id"], item) for item in first_pass["findings"]],
    }


def tally(payload: dict) -> dict:
    rows = payload["findings"]
    return {
        "total": len(rows),
        **{v: sum(item["verdict"] == v for item in rows) for v in ("keep", "lowered", "reject")},
        "cannot_verify": sum(item["verdict"] == "reject" and "cannot-verify" in item["reason"] for item in rows),
    }
