import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

import pytest
from minisweagent.environments.local import LocalEnvironment
from minisweagent.exceptions import Submitted

from openauditowl.config import ReviewConfig
from openauditowl.environment import (
    SUBMIT_MARKER,
    AgentSandbox,
    ArtifactGatedEnvironment,
    create_environment,
    evidence_links,
    paper_links,
    run_sandbox_root,
)


def test_artifact_gate_blocks_submit_until_file_exists(tmp_path):
    env = ArtifactGatedEnvironment(cwd=str(tmp_path), required_artifacts=("findings_verified.json",))
    output = {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 0, "exception_info": ""}
    env._check_finished(output)
    assert output["returncode"] == 1 and "findings_verified.json" in output["output"]
    (tmp_path / "findings_verified.json").write_text("{}")
    ok = {"output": "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT\n", "returncode": 0, "exception_info": ""}
    with pytest.raises(Submitted):
        env._check_finished(ok)


def test_artifact_gate_ignores_regular_commands(tmp_path):
    env = ArtifactGatedEnvironment(cwd=str(tmp_path), required_artifacts=("audit.md",))
    output = {"output": "hello\n", "returncode": 0, "exception_info": ""}
    env._check_finished(output)
    assert output["output"] == "hello\n"


def test_submit_marker_as_last_line_is_accepted(tmp_path):
    # The common failure: `... && openauditowl submit` was ignored because only
    # the first stdout line counted. The marker is now accepted as the last line.
    (tmp_path / "audit.md").write_text("report")
    env = ArtifactGatedEnvironment(cwd=str(tmp_path), required_artifacts=("audit.md",))
    output = {"output": "OK: 2 findings\n" + SUBMIT_MARKER + "\n", "returncode": 0, "exception_info": ""}
    with pytest.raises(Submitted) as exc:
        env._check_finished(output)
    assert exc.value.messages[0]["extra"]["exit_status"] == "Submitted"
    assert "OK: 2 findings" in exc.value.messages[0]["extra"]["submission"]


def test_submit_marker_that_is_not_last_is_refused(tmp_path):
    (tmp_path / "audit.md").write_text("report")
    env = ArtifactGatedEnvironment(cwd=str(tmp_path), required_artifacts=("audit.md",))
    for text in (SUBMIT_MARKER + "\ntrailing output\n", "before\n" + SUBMIT_MARKER + "\nafter\n"):
        output = {"output": text, "returncode": 0, "exception_info": ""}
        env._check_finished(output)
        assert output["returncode"] == 1
        assert "NOT SUBMITTED" in output["output"]


def test_submit_marker_with_failed_command_is_refused(tmp_path):
    (tmp_path / "audit.md").write_text("report")
    env = ArtifactGatedEnvironment(cwd=str(tmp_path), required_artifacts=("audit.md",))
    output = {"output": "boom\n" + SUBMIT_MARKER + "\n", "returncode": 2, "exception_info": ""}
    env._check_finished(output)
    assert output["returncode"] == 1
    assert "NOT SUBMITTED" in output["output"]


def test_submit_marker_still_requires_the_artifact_when_appended(tmp_path):
    env = ArtifactGatedEnvironment(cwd=str(tmp_path), required_artifacts=("audit.md",))
    output = {"output": "ls output\n" + SUBMIT_MARKER + "\n", "returncode": 0, "exception_info": ""}
    env._check_finished(output)
    assert output["returncode"] == 1
    assert "audit.md" in output["output"]


def test_marker_inside_source_text_is_not_a_submission(tmp_path):
    # Reading runtime.py or grepping for the marker must not hijack the output.
    env = ArtifactGatedEnvironment(cwd=str(tmp_path), required_artifacts=("audit.md",))
    output = {
        "output": 'marker = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"\n',
        "returncode": 0,
        "exception_info": "",
    }
    env._check_finished(output)
    assert output["returncode"] == 0
    assert "NOT SUBMITTED" not in output["output"]


# --------------------------------------------------------------------- sandbox


def test_sandbox_keeps_home_tmpdir_and_caches_private(tmp_path):
    first = AgentSandbox.for_phase("audit", tmp_path)
    second = AgentSandbox.for_phase("audit2", tmp_path)
    first.prepare()
    second.prepare()
    env = first.env()
    assert env["HOME"] == str(tmp_path / "audit" / "home")
    assert env["TMPDIR"] == str(tmp_path / "audit" / "tmp")
    assert env["PIP_CACHE_DIR"] != second.env()["PIP_CACHE_DIR"]
    assert Path(env["HOME"]).is_dir() and Path(env["TMPDIR"]).is_dir()


def test_sandbox_venv_shadows_but_still_sees_the_application_stack(tmp_path):
    sandbox = AgentSandbox.for_phase("audit", tmp_path)
    sandbox.prepare()
    if not sandbox.private:  # pragma: no cover - depends on the local toolchain
        pytest.skip("cannot create a private venv in this environment")
    site = sandbox.venv / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages"
    pth = site / "_inherited-stack.pth"
    assert pth.is_file() and sandbox.python.exists()
    inherited = [line for line in pth.read_text().splitlines() if line]
    assert inherited  # an empty .pth would make the ordering check below vacuous
    subprocess.run([str(sandbox.python), "-c", "import typer"], check=True)
    probe = subprocess.run(
        [str(sandbox.python), "-c", "import sys, json; print(json.dumps(sys.path))"],
        capture_output=True,
        text=True,
        check=True,
    )
    paths = json.loads(probe.stdout)
    assert str(site) in paths
    # The arm's own installs must win over the inherited stack.
    position = paths.index(str(site))
    assert all(paths.index(path) > position for path in inherited if path in paths)


def test_sandbox_roots_are_per_run_and_per_agent(tmp_path):
    # Apptainer binds the host's /tmp into every container, so the run name has to
    # separate papers and the phase name has to separate arms.
    first = AgentSandbox.for_phase("audit", tmp_path / "paper-1-run")
    second = AgentSandbox.for_phase("audit", tmp_path / "paper-2-run")
    other_arm = AgentSandbox.for_phase("audit2", tmp_path / "paper-1-run")
    assert first.root != second.root != other_arm.root
    assert first.root != other_arm.root


def test_workspace_links_are_evidence_in_the_work_directory(tmp_path):
    paper = tmp_path / "paper"
    work = tmp_path / "work"
    prior = tmp_path / "prior"
    for directory in (paper, work, prior):
        directory.mkdir()
    (paper / "paper.pdf").write_bytes(b"fixture")
    (paper / "paper_text.txt").write_text("fixture")
    (paper / "metadata.txt").write_text("doi")
    (paper / "code").mkdir()
    (prior / "audit.md").write_text("report")
    (prior / "findings.json").write_text("{}")
    (prior / "_audit_code").mkdir()

    links = paper_links(paper) | evidence_links(prior)
    config = ReviewConfig(audit_model={"model_name": "fixture"})
    env = create_environment(
        config,
        work=work,
        links=links,
        artifacts=("audit.md",),
        sandbox=AgentSandbox.for_phase("verify", tmp_path),
    )
    assert isinstance(env, LocalEnvironment)
    assert (work / "paper.pdf").resolve() == paper / "paper.pdf"
    assert (work / "metadata.txt").resolve() == paper / "metadata.txt"
    assert (work / "audit.md").resolve() == prior / "audit.md"
    assert (work / "_audit_code").resolve() == prior / "_audit_code"


def test_agent_commands_never_see_the_runtime_environment(tmp_path, monkeypatch):
    # The slot pool, the job deadline and the sandbox root are runtime handles: an
    # agent's shell must not be able to see or address them.
    monkeypatch.setenv("REVIEW_SLOT_DIR", "/agents")
    monkeypatch.setenv("REVIEW_MAX_AGENTS", "8")
    monkeypatch.setenv("REVIEW_JOB_DEADLINE", "1700000000")
    monkeypatch.setenv("REVIEW_AGENT_ROOT", "/tmp/openauditowl-agents")
    sandbox = AgentSandbox.for_phase("audit", tmp_path)
    sandbox.prepare()
    work = tmp_path / "work"
    work.mkdir()
    env = create_environment(
        ReviewConfig(audit_model={"model_name": "fixture"}),
        work=work,
        links={},
        artifacts=(),
        sandbox=sandbox,
    )
    output = env.execute({"command": "env; echo home=$HOME"})["output"]
    for name in ("REVIEW_SLOT_DIR", "REVIEW_MAX_AGENTS", "REVIEW_JOB_DEADLINE", "REVIEW_AGENT_ROOT"):
        assert name not in output
    assert f"home={sandbox.root / 'home'}" in output
    assert "PAGER=cat" in output


def test_sandbox_root_separates_papers_that_share_the_container_output(tmp_path, monkeypatch):
    # Apptainer mounts every run at /outputs, so two papers in one node see the
    # same output path; the sandbox must still be theirs alone.
    # The conftest fixture sets the root: drop it to exercise the production default.
    monkeypatch.delenv("REVIEW_AGENT_ROOT")
    first = run_sandbox_root(tmp_path / "paper-a", tmp_path / "outputs")
    second = run_sandbox_root(tmp_path / "paper-b", tmp_path / "outputs")
    again = run_sandbox_root(tmp_path / "paper-a", tmp_path / "outputs")
    assert first != second
    assert first == again
    assert first.parent == Path(tempfile.gettempdir()) / "openauditowl-agents"
    assert first.name.startswith("paper-a-") and second.name.startswith("paper-b-")


def test_importing_the_environment_does_not_print_the_agent_banner():
    # mini-swe-agent prints a startup banner on import; `submit` must emit only the marker.
    # Scrub the variable: test_runtime sets it process-wide during collection.
    child_env = {key: value for key, value in os.environ.items() if key != "MSWEA_SILENT_STARTUP"}
    result = subprocess.run(
        [sys.executable, "-c", "import openauditowl.environment"],
        capture_output=True,
        text=True,
        env=child_env,
    )
    assert result.returncode == 0
    assert result.stdout == ""


def test_sandbox_degrades_when_a_venv_cannot_be_created(tmp_path):
    sandbox = AgentSandbox.for_phase("audit", tmp_path)
    sandbox.root.mkdir(parents=True)
    (sandbox.root / "venv").write_text("not a directory")
    sandbox.prepare()
    assert not sandbox.private
    assert "VIRTUAL_ENV" not in sandbox.env()


def test_existing_work_file_is_not_replaced_by_a_link(tmp_path):
    paper = tmp_path / "paper"
    work = tmp_path / "work"
    for directory in (paper, work):
        directory.mkdir()
    (paper / "paper.pdf").write_bytes(b"paper")
    (work / "paper.pdf").write_text("agent copy")
    create_environment(
        ReviewConfig(audit_model={"model_name": "fixture"}),
        work=work,
        links=paper_links(paper),
        artifacts=(),
        sandbox=AgentSandbox.for_phase("audit", tmp_path),
    )
    assert (work / "paper.pdf").read_text() == "agent copy"
    assert not (work / "paper.pdf").is_symlink()
