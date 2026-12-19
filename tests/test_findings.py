import copy
from pathlib import Path

import pytest
import yaml

from openauditowl.findings import (
    extract_report,
    merge_escalation,
    validate_report,
    validate_union_verification,
    validate_verified,
    write_json,
)
from openauditowl.phases.union import merge_provenance


@pytest.fixture
def finding():
    return {
        "id": "missing-evaluation",
        "category": "missing",
        "topic": "traceability",
        "title": "No evaluation entrypoint",
        "severity": "high",
        "confidence": "high",
        "status": "finding",
        "file": "README.md",
        "line_start": 1,
        "line_end": 1,
        "quote": "Training only",
        "claim": "No evaluation entrypoint exists",
        "concern": "Headline accuracy cannot be computed",
        "resolution": "Release evaluation code",
        "cross_refs": [],
        "validator_pass": {"quote_match": True, "control_flow": True, "condition_satisfiable": True},
    }


def report(finding, fence="yaml finding"):
    return f"```{fence}\n{yaml.safe_dump(finding)}```\n"


def test_extraction_and_empty_reports(tmp_path, finding):
    path = tmp_path / "audit.md"
    path.write_text(report(finding) + report(finding | {"id": "different-defect"}, "finding"))
    rows = extract_report(path, "paper-1")["findings"]
    assert [item["id"] for item in rows] == ["paper-1/missing-evaluation", "paper-1/different-defect"]
    assert rows[0]["id_local"] == finding["id"]
    path.write_text("No findings after an audit.")
    assert extract_report(path)["findings"] == []


@pytest.mark.parametrize(
    "change",
    [
        {"line_start": 0},
        {"line_start": 2},
        {"line_start": True},
        {"validator_pass": {"quote_match": "true", "control_flow": True, "condition_satisfiable": True}},
        {"validator_pass": {"quote_match": False, "control_flow": True, "condition_satisfiable": True}},
        {"file": "paper.pdf", "paper_ref": None},
        {"cross_refs": "other"},
    ],
)
def test_invalid_findings_are_not_silently_dropped(tmp_path, finding, change):
    path = tmp_path / "audit.md"
    path.write_text(report(finding) + report(finding | {"id": "invalid-item"} | change))
    with pytest.raises(ValueError):
        extract_report(path)


def test_duplicate_and_unclosed_fences_fail(tmp_path, finding):
    path = tmp_path / "audit.md"
    for text in (report(finding) * 2, report(finding).removesuffix("```\n")):
        path.write_text(text)
        with pytest.raises(ValueError):
            extract_report(path)


def test_verifier_normalisation_of_nulls_and_empties_is_not_a_change(tmp_path, finding):
    """A verifier may drop nulls and empty lists; the finding's meaning is unchanged."""
    pdf = finding | {
        "id": "pdf-claim",
        "file": "paper.pdf",
        "paper_ref": "Table 2",
        "line_start": None,
        "line_end": None,
        "status": "question",
        "severity": "low",
        "validator_pass": None,
        "cross_refs": [],
    }
    path = tmp_path / "audit.md"
    path.write_text(report(pdf))
    original = extract_report(path, "paper-1")
    row = original["findings"][0]
    assert row["line_start"] is None and row["cross_refs"] == []

    # The verifier "cleans" the JSON: null line numbers, empty cross_refs and the
    # null validator_pass disappear. That must not fail the paper.
    cleaned = {key: value for key, value in row.items() if value is not None and value != []}
    cleaned |= {"verdict": "keep", "reason": "Evidence supports the claim", "changed": "nothing"}
    accepted = validate_verified(original, {"findings": [cleaned]})
    assert accepted["findings"][0]["id"] == row["id"]

    # Real changes and invented fields still fail, and the message names them.
    for change, field in (
        ({"quote": "invented quote"}, "quote"),
        ({"line_start": 3}, "line_start"),
        ({"note": "smuggled"}, "note"),
    ):
        with pytest.raises(ValueError, match=field):
            validate_verified(original, {"findings": [cleaned | change]})


def test_verifier_contract_and_selective_escalation(finding):
    original = {"findings": [finding, finding | {"id": "other-defect"}]}
    kept = finding | {"verdict": "keep", "reason": "Evidence supports claim", "changed": "nothing"}
    lowered = original["findings"][1] | {
        "verdict": "lowered",
        "reason": "Limited impact",
        "changed": "severity high to low",
        "severity": "low",
    }
    first = validate_verified(original, {"findings": [kept, lowered]})
    restored = original["findings"][1] | {
        "verdict": "keep",
        "reason": "Headline result affected",
        "changed": "nothing",
    }
    merged = merge_escalation(original, first, {"findings": [restored]})
    assert merged["findings"] == [kept, restored]
    assert first["findings"][1]["severity"] == "low"
    for bad in (
        {"findings": [kept]},
        {"findings": [kept, kept]},
        {"findings": [kept | {"quote": "invented"}, lowered]},
        {"findings": [kept, lowered | {"severity": "high"}]},
        {"findings": [kept | {"verdict": "cannot-verify"}, lowered]},
    ):
        with pytest.raises(ValueError):
            validate_verified(original, bad)
    with pytest.raises(ValueError):
        merge_escalation(original, first, {"findings": [kept, restored]})
    assert original == {"findings": [finding, finding | {"id": "other-defect"}]}


def test_escalation_keeps_sources_merged_from_folded_duplicates(finding):
    # The first pass folds the audit2 duplicate into the audit row and merges its sources.
    # Escalation validates against the union row, which still lists only one arm, so the
    # merged provenance must come from the first pass.
    original = {
        "findings": [
            finding | {"id": "p/a", "sources": ["audit"]},
            finding | {"id": "p/b", "sources": ["audit2"]},
        ]
    }
    lowered = original["findings"][0] | {
        "verdict": "lowered",
        "reason": "Limited impact",
        "changed": "severity high to low",
        "severity": "low",
    }
    duplicate = original["findings"][1] | {
        "verdict": "reject",
        "reason": "Same defect as p/a",
        "changed": "rejected",
        "duplicate_of": "p/a",
    }
    payload, folds = validate_union_verification(original, {"findings": [lowered, duplicate]})
    merge_provenance(payload, folds, original)
    assert payload["findings"][0]["sources"] == ["audit", "audit2"]

    restored = original["findings"][0] | {
        "verdict": "keep",
        "reason": "Headline result affected",
        "changed": "nothing",
        "sources": ["forged"],
    }
    merged = merge_escalation(original, payload, {"findings": [restored]})
    [row] = merged["findings"]
    assert (row["verdict"], row["severity"]) == ("keep", "high")
    assert row["sources"] == ["audit", "audit2"]


def test_reject_preserves_original_and_questions_cannot_be_promoted(finding):
    rejected = finding | {"verdict": "reject", "reason": "cannot-verify: missing GPU", "changed": "rejected"}
    original = {"findings": [finding]}
    assert validate_verified(original, {"findings": [rejected]})["findings"][0]["status"] == "finding"
    question = copy.deepcopy(finding | {"status": "question", "severity": "low"})
    with pytest.raises(ValueError):
        validate_verified(
            {"findings": [question]},
            {
                "findings": [
                    question | {"status": "finding", "verdict": "lowered", "reason": "bad", "changed": "promoted"}
                ]
            },
        )


def test_folds_resolve_local_slugs_and_flatten_chains(finding):
    rows = {name: finding | {"id": f"paper/{name}", "id_local": name} for name in ("a", "b", "c")}
    original = {"findings": list(rows.values())}
    keep = rows["c"] | {"verdict": "keep", "reason": "Evidence checked", "changed": "nothing"}

    def fold(name, target):
        return rows[name] | {
            "verdict": "reject",
            "reason": f"duplicate of {target}: same defect",
            "changed": "duplicate",
            "duplicate_of": target,
        }

    # The verifier names the target by its local slug instead of the full id.
    judged = {"findings": [fold("a", "c"), fold("b", "paper/c"), keep]}
    payload, folds = validate_union_verification(original, judged)
    assert [row["id"] for row in payload["findings"]] == ["paper/c"]
    assert folds == {"paper/a": "paper/c", "paper/b": "paper/c"}

    # A -> B -> C is flattened to A -> C and B -> C.
    judged = {"findings": [fold("a", "paper/b"), fold("b", "c"), keep]}
    payload, folds = validate_union_verification(original, judged)
    assert [row["id"] for row in payload["findings"]] == ["paper/c"]
    assert folds == {"paper/a": "paper/c", "paper/b": "paper/c"}

    for bad, message in (
        ({"findings": [fold("a", "paper/a"), fold("b", "c"), keep]}, "loops"),
        ({"findings": [fold("a", "paper/b"), fold("b", "paper/a"), keep]}, "loops"),
        ({"findings": [fold("a", "nowhere"), fold("b", "c"), keep]}, "not a finding"),
    ):
        with pytest.raises(ValueError, match=message):
            validate_union_verification(original, bad)


def keep(row, changed="nothing"):
    return row | {"verdict": "keep", "reason": "Evidence supports the claim", "changed": changed}


def test_bare_relative_report_path_uses_the_file_stem(tmp_path, finding, monkeypatch):
    (tmp_path / "audit.md").write_text(report(finding))
    monkeypatch.chdir(tmp_path)
    payload = extract_report(Path("audit.md"))
    assert payload["audit"] == "audit"
    assert payload["findings"][0]["id"] == "audit/missing-evaluation"


def test_finding_like_fences_that_do_not_match_are_rejected(tmp_path, finding):
    path = tmp_path / "audit.md"
    body = yaml.safe_dump(finding)
    for text in (
        f"  ```yaml finding\n{body}```\n",
        f"```yaml Finding\n{body}```\n",
        f"```yaml findings\n{body}```\n",
    ):
        path.write_text(text)
        with pytest.raises(ValueError, match="Malformed or unclosed finding fence"):
            extract_report(path)
    path.write_text(report(finding))
    assert len(extract_report(path)["findings"]) == 1


@pytest.mark.parametrize("bad_id", ["Bad_ID", "has space", "-leading", "trailing-", "a" * 41])
def test_finding_ids_must_be_kebab_case_slugs(tmp_path, finding, bad_id):
    path = tmp_path / "audit.md"
    path.write_text(report(finding | {"id": bad_id}))
    with pytest.raises(ValueError, match="kebab-case slug"):
        extract_report(path)
    path.write_text(report(finding | {"id": "a" * 40}))
    assert len(extract_report(path)["findings"][0]["id_local"]) == 40


def test_csv_evidence_requires_a_row(tmp_path, finding):
    path = tmp_path / "audit.md"
    path.write_text(report(finding | {"file": "out/tables/results.csv"}))
    with pytest.raises(ValueError, match="CSV evidence requires csv_row"):
        extract_report(path)
    path.write_text(report(finding | {"file": "out/tables/results.csv", "csv_row": 2}))
    assert extract_report(path)["findings"][0]["csv_row"] == 2


def test_url_evidence_requires_a_parseable_retrieval_time(tmp_path, finding):
    path = tmp_path / "audit.md"
    url = finding | {"file": "https://example.org/results"}
    path.write_text(report(url))
    with pytest.raises(ValueError, match="URL evidence requires url_retrieved_at"):
        extract_report(path)
    path.write_text(report(url | {"url_retrieved_at": "yesterday"}))
    with pytest.raises(ValueError):
        extract_report(path)
    path.write_text(report(url | {"url_retrieved_at": "2026-01-01T00:00:00Z"}))
    assert extract_report(path)["findings"][0]["url_retrieved_at"].startswith("2026-01-01")


def test_duplicate_original_ids_are_rejected(finding):
    row = keep(finding)
    with pytest.raises(ValueError, match="duplicate IDs"):
        validate_verified({"findings": [finding, finding]}, {"findings": [row]})


def test_verifier_duplicate_ids_are_rejected(finding):
    row = keep(finding)
    with pytest.raises(ValueError, match="exactly once"):
        validate_verified({"findings": [finding]}, {"findings": [row, row]})
    # Two originals share the id but the verifier emits it once: the id-set check
    # alone passes, only the baseline length check catches the collapsed row.
    with pytest.raises(ValueError, match="duplicate IDs"):
        validate_verified({"findings": [finding, finding]}, {"findings": [row]})


def test_keep_must_report_no_change(finding):
    with pytest.raises(ValueError, match="changed: nothing"):
        validate_verified({"findings": [finding]}, {"findings": [keep(finding, "severity high to low")]})


def test_keep_cannot_change_grades(finding):
    low = finding | {"severity": "low"}
    raised = keep(low) | {"severity": "high"}
    with pytest.raises(ValueError, match="Only lowered"):
        validate_verified({"findings": [low]}, {"findings": [raised]})


def test_real_grade_increase_is_rejected(finding):
    low = finding | {"severity": "low", "confidence": "low"}
    raised = low | {
        "verdict": "lowered",
        "reason": "Worse than reported",
        "changed": "severity low to high",
        "severity": "high",
    }
    with pytest.raises(ValueError, match="cannot increase grades"):
        validate_verified({"findings": [low]}, {"findings": [raised]})


def test_fold_row_must_be_a_reject(finding):
    rows = {name: finding | {"id": f"paper/{name}", "id_local": name} for name in ("a", "b")}
    folded = rows["a"] | {
        "verdict": "keep",
        "reason": "duplicate of b",
        "changed": "nothing",
        "duplicate_of": "paper/b",
    }
    judged = {"findings": [folded, keep(rows["b"])]}
    with pytest.raises(ValueError, match="must be rejected"):
        validate_union_verification({"findings": list(rows.values())}, judged)

    rejected = rows["a"] | {
        "verdict": "reject",
        "reason": "duplicate of b",
        "changed": "duplicate",
        "duplicate_of": "paper/b",
    }
    with pytest.raises(ValueError, match="not allowed"):
        validate_verified({"findings": list(rows.values())}, {"findings": [rejected, keep(rows["b"])]})


def test_host_owned_sources_are_restored_and_forgeries_dropped(finding):
    host = finding | {"sources": ["https://example.org/host"]}
    out = validate_verified({"findings": [host]}, {"findings": [keep(host) | {"sources": ["https://evil.example"]}]})
    assert out["findings"][0]["sources"] == ["https://example.org/host"]
    out = validate_verified(
        {"findings": [finding]}, {"findings": [keep(finding) | {"sources": ["https://evil.example"]}]}
    )
    assert "sources" not in out["findings"][0]


def test_write_json_refuses_a_symlink_target(tmp_path):
    real = tmp_path / "real.json"
    real.write_text("{}")
    link = tmp_path / "link.json"
    link.symlink_to(real)
    with pytest.raises(ValueError, match="symlink"):
        write_json(link, {"findings": []})
    assert real.read_text() == "{}"


def test_validate_report_requires_headings_not_prose(tmp_path, audit_text):
    path = tmp_path / "audit.md"
    path.write_text(audit_text)
    validate_report(path)

    path.write_text(audit_text.replace("## Scoreboard\n", "We filled in the scoreboard.\n"))
    with pytest.raises(ValueError, match="scoreboard"):
        validate_report(path)

    # A heading quoted inside an indented fenced example is not the real section.
    path.write_text(
        audit_text.replace("## Scoreboard\n", "Example:\n\n    ```markdown\n    ## Scoreboard\n    ```\n\n")
    )
    with pytest.raises(ValueError, match="scoreboard"):
        validate_report(path)

    # `\s` would let `##` and the label sit on separate lines; that is not a heading.
    path.write_text(audit_text.replace("## Scoreboard\n", "##\nscoreboard\n"))
    with pytest.raises(ValueError, match="scoreboard"):
        validate_report(path)
    path.write_text(audit_text.replace("## missing\n", "##\nmissing\n"))
    with pytest.raises(ValueError, match="missing"):
        validate_report(path)


def test_validate_report_accepts_numbered_and_annotated_section_headings(tmp_path, audit_text):
    path = tmp_path / "audit.md"
    path.write_text(
        audit_text.replace("## Traceability\n", "## 2. Traceability table (Rule G)\n")
        .replace("## Top take-aways\n", "## 5. Top take-aways (ranked by severity × confidence)\n")
        .replace("## Items that genuinely look fine\n", "## 6. Items that genuinely look fine\n")
    )
    validate_report(path)


def test_validate_report_accepts_bold_closing_section_labels(tmp_path, audit_text):
    path = tmp_path / "audit.md"
    path.write_text(
        audit_text.replace("## Top take-aways\n", "**Top take-aways** (ranked by severity × confidence)\n")
        .replace("## Items that genuinely look fine\n", "**Items that genuinely look fine**\n")
        .replace("## Open questions for the authors\n", "**Open questions for the authors**\n")
    )
    validate_report(path)
