import logging
import re
import threading
from pathlib import Path

import pytest

from openauditowl.config import ReviewConfig
from openauditowl.logging_setup import (
    configure_logging,
    env_log_file,
    log_context,
    log_path_for,
    owned_handlers,
)
from openauditowl.pipeline import run_review

from .conftest import audit_report
from .test_pipeline import SUBMIT, replay, write_file

LINE = re.compile(
    r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{3}Z "
    r"(DEBUG|INFO|WARNING|ERROR|CRITICAL)\s+"
    r"([\w.]+):(\w+):(\d+) (.*?) \| (.*)$"
)


@pytest.fixture
def log_file(tmp_path):
    path = configure_logging(log_file=tmp_path / "review.log", level="DEBUG")
    yield path
    # Drop our handlers so later tests do not write into this tmp_path.
    configure_logging(quiet=True)


def lines(path):
    return [line for line in Path(path).read_text(encoding="utf-8").splitlines() if line]


def test_every_line_names_the_module_function_and_source_line(log_file):
    with log_context(paper="paper-1"):
        logging.getLogger("openauditowl.test_logging").info("phase_start model=fixture")
    (line,) = lines(log_file)
    match = LINE.match(line)
    assert match, line
    assert match.group(1) == "INFO"
    assert match.group(2) == "openauditowl.test_logging"
    assert match.group(3) == "test_every_line_names_the_module_function_and_source_line"
    assert int(match.group(4)) > 0
    assert "paper=paper-1" in match.group(5)
    assert match.group(6) == "phase_start model=fixture"


def test_configuring_twice_replaces_only_our_handlers(log_file, caplog):
    configure_logging(log_file=log_file, level="DEBUG")
    logger = logging.getLogger("openauditowl.test_logging")
    with caplog.at_level(logging.INFO):
        logger.info("one_line_only")
    assert [line for line in lines(log_file) if "one_line_only" in line] != []
    assert len([line for line in lines(log_file) if "one_line_only" in line]) == 1
    assert any("one_line_only" in record.getMessage() for record in caplog.records)


def test_quiet_writes_the_file_only(tmp_path):
    path = configure_logging(log_file=tmp_path / "review.log", quiet=True)
    assert path is not None
    assert [type(handler) for handler in owned_handlers()] == [logging.FileHandler]
    configure_logging(log_file=tmp_path / "loud.log")
    assert sorted(type(handler).__name__ for handler in owned_handlers()) == [
        "FileHandler",
        "StreamHandler",
    ]
    configure_logging(quiet=True)


def test_context_is_per_thread(log_file):
    seen = {}

    def worker():
        with log_context(phase="audit2", slot=3):
            logging.getLogger("openauditowl.test_logging").info("from_the_arm")
        seen["after"] = True

    thread = threading.Thread(target=worker, name="audit-arm-1")
    thread.start()
    thread.join()
    assert seen["after"]
    arm_line = [line for line in lines(log_file) if "from_the_arm" in line][0]
    assert "phase=audit2" in arm_line and "slot=3" in arm_line


@pytest.mark.filterwarnings("ignore::pytest.PytestUnhandledThreadExceptionWarning")
def test_an_exception_in_a_thread_is_logged(log_file):
    def boom():
        raise RuntimeError("arm crashed")

    thread = threading.Thread(target=boom, name="audit-arm-0")
    thread.start()
    thread.join()
    text = "\n".join(lines(log_file))
    assert "unhandled_exception" in text
    assert "arm crashed" in text and "audit-arm-0" in text
    assert "RuntimeError" in text


def test_a_failed_phase_leaves_its_traceback(log_file, paper, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", "not a report"), SUBMIT))
    with pytest.raises(ValueError, match="Missing report heading"):
        run_review(paper, tmp_path / "run", config, audit_only=True)
    text = "\n".join(lines(log_file))
    assert "phase_failed phase=audit" in text
    assert "Traceback (most recent call last)" in text
    assert "Missing report heading" in text


def test_the_run_start_block_answers_which_run_this_is(log_file, paper, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", audit_report("missing-evaluation")), SUBMIT))
    run_review(paper, tmp_path / "run", config, audit_only=True)
    text = "\n".join(lines(log_file))
    for marker in (
        "run_start paper=paper",
        "run_start models audit=",
        "run_start config arms=1",
        "run_start method sha256=",
        "run_start host hostname=",
        "run_start slots dir=",
        "run_start deadline at=",
        "run_start sandbox=",
        "run_complete paper=paper",
    ):
        assert marker in text, marker


def test_a_pre_existing_log_does_not_block_a_new_run(log_file, paper, tmp_path):
    # The CLI creates <output>/review.log before the run checks the directory.
    output = tmp_path / "run"
    output.mkdir()
    (output / "review.log").write_text("")
    config = ReviewConfig(audit_model=replay(write_file("audit.md", audit_report("missing-evaluation")), SUBMIT))
    run_review(paper, output, config, audit_only=True)
    assert (output / "run.json").exists()


def test_resume_appends_and_says_what_was_reused(log_file, paper, tmp_path):
    config = ReviewConfig(audit_model=replay(write_file("audit.md", audit_report("missing-evaluation")), SUBMIT))
    output = tmp_path / "run"
    run_review(paper, output, config, audit_only=True)
    run_review(paper, output, config, resume=True, audit_only=True)
    text = "\n".join(lines(log_file))
    assert text.count("run_start paper=paper") == 2
    assert "phase_reused phase=audit" in text
    assert "run_opened mode=resume" in text


def test_log_path_defaults_and_overrides(monkeypatch, tmp_path):
    monkeypatch.delenv("REVIEW_LOG_FILE", raising=False)
    assert log_path_for(tmp_path) == tmp_path / "review.log"
    monkeypatch.setenv("REVIEW_LOG_FILE", str(tmp_path / "elsewhere.log"))
    assert env_log_file() == tmp_path / "elsewhere.log"
    assert log_path_for(tmp_path) == tmp_path / "elsewhere.log"
