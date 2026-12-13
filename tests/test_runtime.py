from pathlib import Path
from types import SimpleNamespace

from jinja2 import StrictUndefined, Template

from openauditowl.runtime import (
    FORMAT_ERROR,
    OBSERVATION,
    OBSERVATION_NO_MULTIMODAL,
    SYSTEM,
    artifacts_for,
    phase_kind,
    read_prompt,
    render_system,
    strip_comments,
    task_prompt,
)


def test_format_error_template_names_the_submit_command_and_attempt():
    rendered = Template(FORMAT_ERROR, undefined=StrictUndefined).render(
        error="No tool calls found", attempt=2, reply="I am done."
    )
    assert "openauditowl submit" in rendered
    assert "phase artifact is already written" in rendered
    assert "Consecutive format error: 2" in rendered
    assert "I am done." in rendered
    # The stock LitellmModel does not pass attempt/reply; defaults keep it usable.
    fallback = Template(FORMAT_ERROR, undefined=StrictUndefined).render(error="bad")
    assert "Consecutive format error: ?" in fallback


def test_system_prompt_guides_script_validation_and_paths():
    assert "py_compile" in SYSTEM
    assert "mkdir -p" in SYSTEM
    assert "wait_for.py" in SYSTEM and "sleep N" in SYSTEM
    # Isolation: installs and caches must stay inside the agent's own HOME.
    assert "$HOME/bioenv" in SYSTEM and "$HOME/penv" in SYSTEM
    assert "/tmp/bioenv" not in SYSTEM


def test_vision_disabled_observations_cap_multimodal_markers():
    huge = "<MSWEA_MULTIMODAL_CONTENT>" + "A" * 40000
    output = SimpleNamespace(exception_info="", returncode=0, output=huge)
    with_vision = Template(OBSERVATION, undefined=StrictUndefined).render(output=output)
    without_vision = Template(OBSERVATION_NO_MULTIMODAL, undefined=StrictUndefined).render(output=output)
    assert "characters omitted" not in with_vision  # base64 preserved for multimodal models
    assert "characters omitted" in without_vision  # capped when vision is off
    assert len(without_vision) < 20000


def test_task_prompt_adds_vision_guidance_only_when_enabled():
    enabled = task_prompt("audit", "ns", vision=True)
    disabled = task_prompt("audit", "ns", vision=False)
    assert "VISION ENABLED" in enabled and "VISION DISABLED" not in enabled
    assert "pdf_tools.py image" in enabled
    assert "VISION DISABLED" in disabled and "VISION ENABLED" not in disabled


def test_task_prompt_adds_the_union_contract_only_for_multiple_arms():
    single = task_prompt("verify", "ns", vision=False)
    union = task_prompt("verify", "ns", vision=False, arms=2)
    assert "candidate_duplicates.json" not in single
    assert "candidate_duplicates.json" in union
    assert "duplicate_of" in union
    # The audit prompt embeds the packaged finding schema verbatim.
    assert read_prompt("findings_schema.md") in task_prompt("audit", "ns", vision=True)


def test_prompts_carry_a_license_header_the_agent_never_sees():
    for path in sorted((Path(__file__).parents[1] / "src/openauditowl/prompts").glob("*.md")):
        raw = path.read_text(encoding="utf-8")
        assert raw.startswith("<!--\nSPDX-FileCopyrightText:"), path.name
        assert "SPDX-License-Identifier: CC-BY-4.0" in raw, path.name
        body = read_prompt(path.name)
        assert body.startswith("# ") and "SPDX" not in body, path.name
    for kind in ("audit", "verify", "escalate"):
        assert "SPDX" not in task_prompt(kind, "ns", vision=True, arms=2)


def test_strip_comments_removes_every_comment_and_keeps_the_text():
    text = "<!--\nheader\n-->\n\n# Title\n\nkeep <!-- inline --> this\n<!-- own line -->\nnext\n<!--a-->x<!--b-->\n"
    assert strip_comments(text) == "# Title\n\nkeep this\nnext\nx"


def test_multi_arm_note_is_added_only_when_arms_run_in_parallel():
    single = render_system(Path("/outputs/audit/work"), arms=1)
    multi = render_system(Path("/outputs/audit/work"), arms=2)
    assert "private to you" not in single
    assert "private to you" in multi and "independent audits" in multi
    assert multi.startswith(single)


def test_system_prompt_uses_the_phase_workspace():
    text = render_system(Path("/outputs/verify/work"))
    assert "/outputs/verify/work" in text
    assert "/outputs/audit/work" not in text
    assert "{WORKSPACE}" not in text


def test_arm_phase_names_share_the_audit_contract():
    assert phase_kind("audit") == "audit"
    assert phase_kind("audit2") == "audit"
    assert phase_kind("verify") == "verify"
    assert artifacts_for("audit") == ("audit.md",)
    assert artifacts_for("verify") == ("findings_verified.json",)
    assert artifacts_for("verify", arms=2) == ("findings_verified.json", "audit.md")
    assert artifacts_for("escalate", arms=2) == ("findings_verified.json",)
