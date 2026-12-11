import json

import pytest

from openauditowl.config import ReviewConfig
from openauditowl.pipeline import run_review

from .conftest import finding_row
from .scenarios import (
    EVAL_REPORT,
    SEED_REPORT,
    SEED_ROW,
    VERIFY_FOLD,
    VERIFY_KEEP_ALL,
    arm_reports,
    build_config,
    merged_report,
)
from .support import SUBMIT, replay


def test_two_arms_union_into_one_verified_review(paper, tmp_path):
    report = merged_report(tmp_path / "merged.md", finding_row("missing-evaluation"), SEED_ROW)
    config = build_config(arm_reports({"audit": EVAL_REPORT, "audit2": SEED_REPORT}), VERIFY_KEEP_ALL, report=report)
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["tally"] == {
        "total": 2,
        "keep": 2,
        "lowered": 0,
        "reject": 0,
        "cannot_verify": 0,
        "raw_total": 2,
        "duplicate": 0,
    }
    verified = json.loads((output / "findings_verified.json").read_text())
    assert {row["id"] for row in verified["findings"]} == {
        "paper/missing-evaluation",
        "paper/no-seed",
    }
    audited = json.loads((output / "findings.json").read_text())
    assert [row["sources"] for row in audited["findings"]] == [["audit"], ["audit2"]]
    assert "verdict" not in audited["findings"][0]
    union = json.loads((output / "union.json").read_text())
    assert union["counts"]["raw"] == 2
    for name in ("audit-1.md", "audit-2.md", "audit.md"):
        assert (output / name).exists()
    assert json.loads((output / "run.json").read_text())["phases"]["audit2"]["status"] == "completed"
    assert result["phases"]["verify"]["report"] == {"source": "accepted"}


def test_duplicate_rows_are_folded_and_counted_apart(paper, tmp_path):
    report = merged_report(tmp_path / "merged.md", finding_row("missing-evaluation"))
    config = build_config(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), VERIFY_FOLD, report=report)
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    # The slug collided, so the second row was disambiguated instead of lost.
    judged = json.loads((output / "verify/work/findings_judged.json").read_text())
    assert {row["id"] for row in judged["findings"]} == {
        "paper/missing-evaluation",
        "paper/missing-evaluation-a2",
    }
    verified = json.loads((output / "findings_verified.json").read_text())
    assert len(verified["findings"]) == 1
    assert verified["findings"][0]["sources"] == ["audit", "audit2"]
    assert result["tally"] == {
        "total": 1,
        "keep": 1,
        "lowered": 0,
        "reject": 0,
        "cannot_verify": 0,
        "raw_total": 2,
        "duplicate": 1,
    }
    union = json.loads((output / "union.json").read_text())
    assert union["slug_collisions"] == ["missing-evaluation"]
    assert list(union["folds"].values()) == ["paper/missing-evaluation"]
    audited = json.loads((output / "findings.json").read_text())
    assert [row["id"] for row in audited["findings"]] == ["paper/missing-evaluation"]


def test_a_failed_arm_does_not_lose_the_review(paper, tmp_path):
    config = build_config(
        arm_reports({"audit": EVAL_REPORT, "audit2": "not a report"}),
        """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='ok', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY""",
    )
    output = tmp_path / "run"
    result = run_review(paper, output, config)

    assert result["status"] == "completed"
    assert result["phases"]["audit2"]["status"] == "failed"
    assert result["tally"]["total"] == 1
    # With one surviving arm the run is a plain single-arm review: no union.
    assert not (output / "union.json").exists()
    assert not (output / "audit-2.md").exists()
    assert (output / "findings_verified.json").exists()


def test_resume_reuses_arms_and_verification(paper, tmp_path):
    report = merged_report(tmp_path / "merged.md", finding_row("missing-evaluation"), SEED_ROW)
    config = build_config(arm_reports({"audit": EVAL_REPORT, "audit2": SEED_REPORT}), VERIFY_KEEP_ALL, report=report)
    output = tmp_path / "run"
    first = run_review(paper, output, config)
    # Replaying the same config must not call any model twice.
    again = run_review(paper, output, config, resume=True)
    assert again["tally"] == first["tally"]
    assert not (output / "attempts").exists()


def test_republishing_refuses_a_symlinked_arm_report(paper, tmp_path):
    config = ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_reports({"audit": EVAL_REPORT, "audit2": EVAL_REPORT}), SUBMIT),
    )
    output = tmp_path / "run"
    run_review(paper, output, config, audit_only=True)
    target = tmp_path / "elsewhere.md"
    (output / "audit-2.md").unlink()
    (output / "audit-2.md").symlink_to(target)
    with pytest.raises(ValueError, match="symlink"):
        run_review(paper, output, config, resume=True, audit_only=True)
    assert not target.exists()
