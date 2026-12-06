"""Union of independent audit arms."""

from __future__ import annotations

import logging
import re
from collections import defaultdict
from dataclasses import dataclass, field
from pathlib import Path

import yaml

from ..findings import RANK, extract_report, now, validate_report, write_json

logger = logging.getLogger(__name__)

CATEGORIES = ("missing", "bug", "difference", "methodology")
STOPWORDS = frozenset(
    "a an and are as at be by code data for from in into is it its no not of on or paper "
    "repo repository report reported result results that the their this to was were with".split()
)
MATCH_THRESHOLD = 0.30
LINE_WINDOW = 3
MAX_ID_CHARS = 40


def arm_slug(name: str) -> str:
    """``audit`` -> ``a1``, ``audit2`` -> ``a2``, for collision suffixes."""
    suffix = name.removeprefix("audit")
    return f"a{suffix or 1}"


def disambiguate(local: str, arm: str, counter: int | None = None) -> str:
    """Append an arm/attempt suffix while keeping the kebab-case ID length limit."""
    tail = f"-{arm}" + (f"-{counter}" if counter else "")
    return f"{local[: MAX_ID_CHARS - len(tail)]}{tail}"


def slug(row: dict) -> str:
    """A row's local, human-readable id, however the payload was assembled."""
    return row.get("id_local") or str(row.get("id", "")).rsplit("/", 1)[-1]


@dataclass(frozen=True)
class ArmAudit:
    name: str
    work: Path
    payload: dict


@dataclass
class Union:
    """The deduplicated-by-nobody union the verifier starts from."""

    paper: str
    payload: dict
    counts: dict
    candidates: list[list[str]] = field(default_factory=list)
    collisions: list[str] = field(default_factory=list)
    folds: dict[str, str] = field(default_factory=dict)

    @property
    def rows(self) -> list[dict]:
        return self.payload["findings"]

    def document(self) -> dict:
        return {
            "schema_version": "1",
            "paper": self.paper,
            "generated_at": now(),
            "counts": self.counts,
            "slug_collisions": self.collisions,
            "candidate_duplicates": self.candidates,
            "folds": self.folds,
            "findings": self.rows,
        }

    def write(self, path: Path) -> None:
        write_json(path, self.document())


def build(arms: list[ArmAudit], paper: str) -> Union:
    """Merge arm payloads into one well-formed payload with provenance."""
    rows: list[dict] = []
    seen: set[str] = set()
    collisions: list[str] = []
    per_arm: dict[str, int] = {}
    for arm in arms:
        arm_rows = arm.payload.get("findings", [])
        per_arm[arm.name] = len(arm_rows)
        for original in arm_rows:
            row = dict(original)
            local = row.get("id_local") or row["id"].rsplit("/", 1)[-1]
            unique = local
            if f"{paper}/{unique}" in seen:
                collisions.append(local)
                unique = disambiguate(local, arm_slug(arm.name))
                counter = 2
                while f"{paper}/{unique}" in seen:
                    unique = disambiguate(local, arm_slug(arm.name), counter)
                    counter += 1
            seen.add(f"{paper}/{unique}")
            row.update(id=f"{paper}/{unique}", id_local=unique, audit=paper)
            if len(arms) > 1:
                row["sources"] = [arm.name]
            rows.append(row)
    candidates = candidate_clusters(rows)
    counts = {
        "arms": per_arm,
        "raw": sum(per_arm.values()),
        "union": len(rows),
        "candidate_clusters": len(candidates),
        "candidate_rows": sum(len(cluster) for cluster in candidates),
    }
    payload = {
        "schema_version": "1",
        "audit": paper,
        "generated_at": now(),
        "findings": rows,
    }
    logger.info(
        "union_built raw=%d union=%d arms=%s collisions=%s candidates=%d",
        counts["raw"],
        counts["union"],
        ",".join(f"{name}:{total}" for name, total in per_arm.items()),
        ",".join(collisions) or "-",
        len(candidates),
    )
    return Union(paper=paper, payload=payload, counts=counts, candidates=candidates, collisions=collisions)


def _tokens(row: dict) -> set[str]:
    text = " ".join(str(row.get(key, "")) for key in ("title", "claim"))
    return {word for word in re.findall(r"[a-z0-9]+", text.lower()) if len(word) > 2 and word not in STOPWORDS}


def _similar(left: dict, right: dict) -> bool:
    if left.get("category") != right.get("category"):
        return False
    if left.get("file") == right.get("file"):
        start_a, end_a = left.get("line_start"), left.get("line_end")
        start_b, end_b = right.get("line_start"), right.get("line_end")
        if None not in (start_a, end_a, start_b, end_b):
            if start_a - LINE_WINDOW <= end_b and start_b - LINE_WINDOW <= end_a:
                return True
    a, b = _tokens(left), _tokens(right)
    return bool(a and b) and len(a & b) / len(a | b) >= MATCH_THRESHOLD


def candidate_clusters(rows: list[dict]) -> list[list[str]]:
    """Advisory duplicate clusters across arms."""
    parent = {row["id"]: row["id"] for row in rows}

    def find(identifier: str) -> str:
        while parent[identifier] != identifier:
            parent[identifier] = parent[parent[identifier]]
            identifier = parent[identifier]
        return identifier

    for index, left in enumerate(rows):
        for right in rows[index + 1 :]:
            sources_left = set(left.get("sources") or ())
            sources_right = set(right.get("sources") or ())
            if sources_left and sources_right and sources_left == sources_right:
                continue
            if _similar(left, right):
                parent[find(left["id"])] = find(right["id"])
    grouped: dict[str, list[str]] = defaultdict(list)
    for row in rows:
        grouped[find(row["id"])].append(row["id"])
    clusters = [sorted(ids) for ids in grouped.values() if len(ids) > 1]
    return sorted(clusters, key=lambda ids: (-len(ids), ids))


def merge_provenance(payload: dict, folds: dict[str, str], original: dict) -> None:
    """Merge a folded row's ``sources`` into the survivor it was folded into."""
    by_id = {row["id"]: row for row in original.get("findings", [])}
    incoming: dict[str, set[str]] = defaultdict(set)
    for duplicate, survivor in folds.items():
        incoming[survivor] |= set(by_id.get(duplicate, {}).get("sources") or ())
    for row in payload.get("findings", []):
        sources = set(row.get("sources") or ())
        row["sources"] = sorted(sources | incoming.get(row["id"], set()))


HIDDEN_IN_REPORT = frozenset(
    {"verdict", "reason", "changed", "duplicate_of", "sources", "audit_md_line", "id", "id_local", "audit"}
)


def finding_payload(row: dict) -> dict:
    """The report-visible form of a row."""
    visible = {key: value for key, value in row.items() if key not in HIDDEN_IN_REPORT}
    visible["id"] = slug(row)
    return visible


def _ordered(rows: list[dict]) -> list[dict]:
    category_rank = {name: index for index, name in enumerate(CATEGORIES)}
    return sorted(
        rows,
        key=lambda row: (
            category_rank.get(row.get("category"), len(CATEGORIES)),
            -RANK.get(row.get("severity"), 0),
            -RANK.get(row.get("confidence"), 0),
            slug(row),
        ),
    )


def _fence(row: dict) -> str:
    visible = finding_payload(row)
    return "```yaml finding\n" + yaml.safe_dump(visible, sort_keys=False) + "```\n"


def _scoreboard_row(rows: list[dict], category: str) -> str:
    selected = [row for row in rows if row.get("category") == category]
    worst = max((row.get("severity", "low") for row in selected), key=lambda grade: RANK.get(grade, 0), default="-")
    return f"| {category} | {len(selected)} | {worst} | |"


def render_report(payload: dict, *, arms: list[str] | None = None) -> str:
    """Render a valid ``audit.md`` from a findings payload, deterministically."""
    paper = payload.get("audit") or "paper"
    rows = _ordered(payload.get("findings", []))
    lines = [f"# Audit — {paper}", ""]
    if arms and len(arms) > 1:
        lines += [
            f"This report merges {len(arms)} independent audit passes ({', '.join(arms)}). "
            "A defect reported by more than one pass appears once; `sources` in "
            "`findings.json` records which passes found it.",
            "",
        ]
    lines += [
        "## Traceability",
        "| Finding | Category | Severity | Evidence | Sources |",
        "|---|---|---|---|---|",
    ]
    for row in rows:
        evidence = row.get("file", "")
        if row.get("line_start"):
            evidence += f":{row['line_start']}-{row.get('line_end', row['line_start'])}"
        lines.append(
            f"| {slug(row)} | {row['category']} | {row['severity']} | `{evidence}` "
            f"| {', '.join(row.get('sources') or ['audit'])} |"
        )
    for category in CATEGORIES:
        lines += ["", f"## {category}", ""]
        selected = [row for row in rows if row.get("category") == category]
        if not selected:
            lines.append("None.")
            continue
        lines.extend(_fence(row) for row in selected)
    lines += ["", "## Scoreboard", "| Category | # findings | Max severity | Note |", "|---|---|---|---|"]
    lines += [_scoreboard_row(rows, category) for category in CATEGORIES]
    takeaways = sorted(rows, key=lambda row: (-RANK.get(row.get("severity"), 0), -RANK.get(row.get("confidence"), 0)))
    lines += ["", "## Top take-aways", ""]
    lines += [f"- {row['title']} ({row['severity']}, {slug(row)})" for row in takeaways[:6]] or ["-"]
    lines += ["", "## Items that genuinely look fine", "- See the per-pass reports.", ""]
    questions = [row for row in rows if row.get("status") == "question"]
    lines += ["## Open questions for the authors", ""]
    lines += [f"- {row['title']} ({slug(row)})" for row in questions] or ["-"]
    return "\n".join(lines).rstrip() + "\n"


def report_view(rows: list[dict]) -> list[tuple]:
    return sorted(
        (slug(row),) + tuple(sorted((key, str(value)) for key, value in row.items() if key not in HIDDEN_IN_REPORT))
        for row in rows
    )


def report_field_differences(report: Path, payload: dict, paper: str | None) -> list[str]:
    """The exact fields where a report disagrees with its sidecar."""
    try:
        extracted = extract_report(report, paper) if paper else extract_report(report)
    except ValueError as exc:
        return [f"report is unreadable: {str(exc).splitlines()[0]}"]
    got = {slug(row): row for row in extracted["findings"]}
    want = {slug(row): row for row in payload["findings"]}
    lines: list[str] = []
    for key in sorted(set(got) - set(want)):
        lines.append(f"{key}: in the report but not in the sidecar")
    for key in sorted(set(want) - set(got)):
        lines.append(f"{key}: in the sidecar but missing from the report")
    for key in sorted(set(got) & set(want)):
        for name in sorted(set(got[key]) | set(want[key])):
            if name in HIDDEN_IN_REPORT or name in {"id", "id_local"}:
                continue
            left, right = got[key].get(name), want[key].get(name)
            if left != right:
                lines.append(f"{key}.{name}: report={str(left)[:120]!r} sidecar={str(right)[:120]!r}")
    return lines


def report_problem(report: Path, payload: dict, paper: str) -> str | None:
    """Why a report cannot stand in for the payload, or ``None`` when it matches."""
    try:
        validate_report(report)
    except ValueError as exc:
        return f"invalid_report({exc})"
    try:
        extracted = extract_report(report, paper)
    except ValueError as exc:
        return f"unparseable_report({exc})"
    expected = report_view(payload["findings"])
    got = report_view(extracted["findings"])
    if expected == got:
        return None
    expected_ids = {row[0] for row in expected}
    got_ids = {row[0] for row in got}
    if expected_ids != got_ids or len(got) != len(expected):
        return (
            f"id_set_diff(missing={len(expected_ids - got_ids)},"
            f"unexpected={len(got_ids - expected_ids)},"
            f"report_rows={len(got)},expected_rows={len(expected)})"
        )
    return "field_diff(same ids, different finding fields)"


def report_matches(report: Path, payload: dict, paper: str) -> bool:
    return report_problem(report, payload, paper) is None
