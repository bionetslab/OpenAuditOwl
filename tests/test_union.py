import json
from pathlib import Path

import pytest
import yaml

from openauditowl.findings import extract_report, validate_report, validate_union_verification
from openauditowl.phases.union import (
    ArmAudit,
    build,
    candidate_clusters,
    merge_provenance,
    render_report,
    report_problem,
)

from .conftest import audit_report, finding_row


def payload(tmp: Path, name: str, *rows) -> dict:
    path = tmp / name
    path.write_text(audit_report(*rows), encoding="utf-8")
    return extract_report(path, "paper")


def arm(tmp: Path, name: str, *rows) -> ArmAudit:
    work = tmp / name / "work"
    work.mkdir(parents=True)
    return ArmAudit(name=name, work=work, payload=payload(tmp, f"{name}.md", *rows))


def test_union_keeps_every_row_and_records_provenance(tmp_path):
    first = arm(tmp_path, "audit", finding_row("missing-evaluation"))
    second = arm(
        tmp_path,
        "audit2",
        finding_row("other-defect", title="No seed", claim="Training uses no seed", line_start=5, line_end=6),
    )
    union = build([first, second], "paper")

    assert [row["id"] for row in union.rows] == ["paper/missing-evaluation", "paper/other-defect"]
    assert [row["sources"] for row in union.rows] == [["audit"], ["audit2"]]
    assert union.counts == {
        "arms": {"audit": 1, "audit2": 1},
        "raw": 2,
        "union": 2,
        "candidate_clusters": 0,
        "candidate_rows": 0,
    }


def test_colliding_slugs_are_disambiguated_not_lost(tmp_path):
    first = arm(tmp_path, "audit", finding_row("missing-evaluation"))
    second = arm(tmp_path, "audit2", finding_row("missing-evaluation"))
    union = build([first, second], "paper")

    assert [row["id"] for row in union.rows] == [
        "paper/missing-evaluation",
        "paper/missing-evaluation-a2",
    ]
    assert union.collisions == ["missing-evaluation"]
    assert {tuple(row["sources"]) for row in union.rows} == {("audit",), ("audit2",)}


def test_candidate_clusters_span_arms_but_never_merge(tmp_path):
    left = arm(
        tmp_path,
        "audit",
        finding_row("no-eval", title="No evaluation entrypoint exists"),
        finding_row(
            "no-baseline",
            title="No seed",
            claim="Training uses no seed",
            file="code/repo/train.py",
            line_start=10,
            line_end=12,
        ),
    )
    right = arm(
        tmp_path,
        "audit2",
        finding_row("no-eval-2", title="No evaluation entrypoint at all"),
    )
    union = build([left, right], "paper")
    assert len(union.rows) == 3  # hints never merge rows
    assert union.candidates == [["paper/no-eval", "paper/no-eval-2"]]


def test_candidate_similarity_respects_category_and_file(tmp_path):
    rows = [
        {"id": "a", "category": "missing", "title": "No seed", "file": "x.py", "sources": ["audit"]},
        {"id": "b", "category": "bug", "title": "No seed", "file": "x.py", "sources": ["audit2"]},
        {"id": "c", "category": "missing", "title": "No seed", "file": "x.py", "sources": ["audit"]},
    ]
    assert candidate_clusters(rows) == []  # different category, and same arm


def test_render_report_is_a_valid_round_tripping_report(tmp_path):
    union = build(
        [
            arm(tmp_path, "audit", finding_row("missing-evaluation")),
            arm(tmp_path, "audit2", finding_row("no-seed", category="methodology", title="No seed")),
        ],
        "paper",
    )
    report = tmp_path / "audit.md"
    report.write_text(render_report(union.payload, arms=["audit", "audit2"]), encoding="utf-8")

    validate_report(report)
    extracted = extract_report(report, "paper")
    assert [row["id_local"] for row in extracted["findings"]] == [
        "missing-evaluation",
        "no-seed",
    ]
    assert "merges 2 independent audit passes" in report.read_text()


def test_render_report_drops_verdict_fields_from_fences(tmp_path):
    payload = {
        "audit": "paper",
        "findings": [
            finding_row("missing-evaluation")
            | {"verdict": "lowered", "reason": "mild", "changed": "severity high to low"}
        ],
    }
    report = tmp_path / "audit.md"
    report.write_text(render_report(payload), encoding="utf-8")
    text = report.read_text()
    assert "verdict" not in text and "lowered" not in text


def base(identifier: str, source: str) -> dict:
    return finding_row(identifier) | {"id": f"paper/{identifier}", "sources": [source]}


def judged(identifier: str, **extra) -> dict:
    return (
        base(identifier, "audit")
        | {
            "verdict": "keep",
            "reason": "evidence checked",
            "changed": "nothing",
        }
        | extra
    )


def test_duplicate_fold_requires_a_surviving_target():
    original = {"findings": [base("a", "audit"), base("b", "audit2"), base("c", "audit2")]}
    valid = {
        "findings": [
            judged("a"),
            judged(
                "b",
                verdict="reject",
                reason="duplicate of paper/a",
                changed="duplicate",
                duplicate_of="paper/a",
            ),
            judged(
                "c",
                verdict="reject",
                reason="duplicate of paper/a",
                changed="duplicate",
                duplicate_of="paper/a",
            ),
        ]
    }
    verified, folds = validate_union_verification(original, valid)
    assert folds == {"paper/b": "paper/a", "paper/c": "paper/a"}
    assert [row["id"] for row in verified["findings"]] == ["paper/a"]
    assert verified["findings"][0]["sources"] == ["audit"]

    chained = {
        "findings": [
            judged("a"),
            judged(
                "b",
                verdict="reject",
                reason="duplicate of paper/a",
                changed="duplicate",
                duplicate_of="paper/a",
            ),
            judged(
                "c",
                verdict="reject",
                reason="duplicate of paper/b",
                changed="duplicate",
                duplicate_of="paper/b",
            ),
        ]
    }
    # A -> B -> C is unambiguous when resolved against the rows, so the host
    # flattens it instead of failing the paper over a chained duplicate.
    verified, folds = validate_union_verification(original, chained)
    assert folds == {"paper/b": "paper/a", "paper/c": "paper/a"}
    assert [row["id"] for row in verified["findings"]] == ["paper/a"]

    self_fold = {"findings": [judged("a"), judged("b"), judged("c", duplicate_of="paper/c")]}
    with pytest.raises(ValueError):
        validate_union_verification(original, self_fold)

    duplicate_missing = {"findings": [judged("a"), judged("b")]}
    with pytest.raises(ValueError):
        validate_union_verification(original, duplicate_missing)

    duplicate_kept = {"findings": [judged("a"), judged("b", duplicate_of="paper/a"), judged("c")]}
    with pytest.raises(ValueError):
        validate_union_verification(original, duplicate_kept)


def test_folds_merge_provenance_into_the_survivor():
    original = {
        "findings": [
            finding_row("a") | {"id": "paper/a", "sources": ["audit"]},
            finding_row("b") | {"id": "paper/b", "sources": ["audit2"]},
        ]
    }
    survivors = {"findings": [finding_row("a") | {"id": "paper/a", "sources": ["audit"]}]}
    merge_provenance(survivors, {"paper/b": "paper/a"}, original)
    assert survivors["findings"][0]["sources"] == ["audit", "audit2"]


def test_duplicate_gate_rejects_folding_when_not_allowed():
    original = {"findings": [finding_row("a") | {"id": "paper/a"}]}
    judged = {
        "findings": [
            finding_row("a")
            | {
                "id": "paper/a",
                "verdict": "reject",
                "reason": "duplicate",
                "changed": "duplicate",
                "duplicate_of": "paper/other",
            }
        ]
    }
    from openauditowl.findings import validate_verified

    with pytest.raises(ValueError):
        validate_verified(original, judged)


def test_union_document_is_json_serialisable(tmp_path):
    union = build([arm(tmp_path, "audit", finding_row("missing-evaluation"))], "paper")
    union.write(tmp_path / "union.json")
    document = json.loads((tmp_path / "union.json").read_text())
    assert document["counts"]["union"] == 1
    assert document["folds"] == {}
    assert yaml.safe_load(yaml.safe_dump(document)) == document


def test_collision_suffix_respects_the_id_length_limit(tmp_path):
    long_slug = "a" * 40
    union = build(
        [
            arm(tmp_path, "audit", finding_row(long_slug)),
            arm(tmp_path, "audit2", finding_row(long_slug)),
        ],
        "paper",
    )
    ids = [row["id_local"] for row in union.rows]
    assert len(set(ids)) == 2
    assert all(len(identifier) <= 40 for identifier in ids)
    assert ids[1].endswith("-a2")


def test_report_problem_explains_why_a_report_is_unusable(tmp_path):
    payload = {
        "audit": "paper",
        "findings": [finding_row("missing-evaluation") | {"id": "paper/missing-evaluation"}],
    }
    report = tmp_path / "audit.md"
    report.write_text(render_report(payload), encoding="utf-8")
    assert report_problem(report, payload, "paper") is None

    extra = {
        "audit": "paper",
        "findings": payload["findings"] + [finding_row("other") | {"id": "paper/other"}],
    }
    report.write_text(render_report(extra), encoding="utf-8")
    assert report_problem(report, payload, "paper").startswith("id_set_diff")

    changed = {"audit": "paper", "findings": [payload["findings"][0] | {"quote": "invented"}]}
    report.write_text(render_report(changed), encoding="utf-8")
    assert report_problem(report, payload, "paper").startswith("field_diff")

    report.write_text("not a report", encoding="utf-8")
    assert report_problem(report, payload, "paper").startswith("invalid_report")
