import json
from functools import partial
from pathlib import Path

import pytest

from openauditowl.config import Limits, ReviewConfig
from openauditowl.environment import paper_links
from openauditowl.phases.audit import validate_audit
from openauditowl.phases.runner import DeadlineExceeded, PhaseRunner
from openauditowl.runlog import RunLog, identity_for
from openauditowl.runtime import task_prompt
from openauditowl.slots import AgentSlots

from .scenarios import EVAL_REPORT
from .support import SUBMIT, replay, write_file


def test_a_phase_that_runs_out_of_steps_keeps_a_valid_artifact(paper, tmp_path):
    # LimitsExceeded used to discard a complete report; the validator decides now.
    config = ReviewConfig(
        audit_model=replay(write_file("audit.md", EVAL_REPORT)),
        limits=Limits(step_limit=1),
    )
    identity = identity_for(paper, config)
    output = tmp_path / "run"
    with RunLog.open(output, identity, resume=False) as log:
        runner = PhaseRunner(
            output=output,
            paper=paper,
            snapshot=identity["input_snapshot"],
            config=config,
            log=log,
            slots=AgentSlots(None),
        )
        result = runner.run(
            "audit",
            kind="audit",
            model=config.audit_model,
            prompt=task_prompt("audit", "paper", vision=False),
            links=paper_links(paper),
            validator=partial(validate_audit, paper_name="paper"),
            arms=1,
        )
    assert not result.reused
    assert result.stats["recovered_from"] == "LimitsExceeded"
    record = json.loads((output / "run.json").read_text())["phases"]["audit"]
    assert record["status"] == "completed"
    assert record["recovered_from"] == "LimitsExceeded"


def test_changed_inputs_invalidate_a_completed_phase(paper, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", EVAL_REPORT), SUBMIT))
    identity = identity_for(paper, config)
    output = tmp_path / "run"
    kwargs = {
        "kind": "audit",
        "model": config.audit_model,
        "prompt": task_prompt("audit", "paper", vision=False),
        "links": paper_links(paper),
        "validator": partial(validate_audit, paper_name="paper"),
        "arms": 1,
    }
    with RunLog.open(output, identity, resume=False) as log:
        runner = PhaseRunner(
            output=output,
            paper=paper,
            snapshot=identity["input_snapshot"],
            config=config,
            log=log,
            slots=AgentSlots(None),
        )
        assert not runner.run("audit", inputs={"upstream": "one"}, **kwargs).reused
        assert runner.run("audit", inputs={"upstream": "one"}, **kwargs).reused
        assert not (output / "attempts").exists()
        assert not runner.run("audit", inputs={"upstream": "two"}, **kwargs).reused
        assert (output / "attempts").exists()


def test_deadline_blocks_a_phase_before_it_starts(paper, tmp_path):
    config = ReviewConfig(audit_model=replay(SUBMIT))
    identity = identity_for(paper, config)
    output = tmp_path / "run"
    with RunLog.open(output, identity, resume=False) as log:
        runner = PhaseRunner(
            output=output,
            paper=paper,
            snapshot=identity["input_snapshot"],
            config=config,
            log=log,
            slots=AgentSlots(None),
            deadline=0.0,
        )
        with pytest.raises(DeadlineExceeded):
            runner.run(
                "audit",
                kind="audit",
                model=config.audit_model,
                prompt="task",
                links=paper_links(paper),
                validator=partial(validate_audit, paper_name="paper"),
                arms=1,
            )
    assert Path(output / "run.json").exists()
