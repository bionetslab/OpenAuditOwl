import pytest

from openauditowl.findings import report_scaffold
from openauditowl.phases.audit import validate_audit


def test_an_empty_audit_may_declare_itself_in_the_scoreboard(tmp_path):
    # The scaffold has no finding fences and an all-zero scoreboard; it used to
    # fail on the wording check alone.
    (tmp_path / "audit.md").write_text(report_scaffold(), encoding="utf-8")
    assert validate_audit(tmp_path, paper_name="paper") == ["audit.md", "findings.json"]


def test_an_empty_audit_still_has_to_say_so(tmp_path):
    text = report_scaffold().replace("| missing | 0 |", "| missing | 1 |")
    (tmp_path / "audit.md").write_text(text, encoding="utf-8")
    with pytest.raises(ValueError, match="all-zero scoreboard"):
        validate_audit(tmp_path, paper_name="paper")


def test_an_empty_audit_accepts_the_phrase_alone(tmp_path):
    text = report_scaffold().replace("| missing | 0 |", "| missing | 1 |")
    (tmp_path / "audit.md").write_text(text + "\nNo findings identified.\n", encoding="utf-8")
    assert validate_audit(tmp_path, paper_name="paper") == ["audit.md", "findings.json"]
