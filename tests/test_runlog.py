import openauditowl.runlog as runlog


def _project(root, lock=b"lock-v1"):
    tools = root / "src" / "openauditowl"
    tools.mkdir(parents=True)
    (tools / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    prompts = tools / "prompts"
    prompts.mkdir()
    (prompts / "audit_prompt.md").write_text("Audit prompt v1\n", encoding="utf-8")
    (root / "pyproject.toml").write_text("[project]\nname = 'openauditowl'\n", encoding="utf-8")
    (root / "uv.lock").write_bytes(lock)
    return tools


def test_method_digest_covers_the_dependency_pins(tmp_path, monkeypatch):
    root = tmp_path / "project"
    tools = _project(root)
    monkeypatch.setattr(runlog, "TOOLS", tools)
    first = runlog.method_digest()
    assert first == runlog.method_digest()

    # A prompt is part of the method: editing it changes the experiment.
    (tools / "prompts" / "audit_prompt.md").write_text("Audit prompt v2\n", encoding="utf-8")
    changed_prompt = runlog.method_digest()
    assert changed_prompt != first

    # A dependency bump is a different experiment, even with identical code.
    (root / "uv.lock").write_bytes(b"lock-v2")
    assert runlog.method_digest() != changed_prompt


def test_method_digest_falls_back_to_the_code_alone(tmp_path, monkeypatch):
    tools = tmp_path / "isolated" / "site-packages" / "openauditowl"
    tools.mkdir(parents=True)
    (tools / "mod.py").write_text("VALUE = 1\n", encoding="utf-8")
    monkeypatch.setattr(runlog, "TOOLS", tools)
    assert runlog.method_digest() == runlog.method_digest()
