import os
import time
from pathlib import Path

import pytest

from openauditowl.slots import (
    DEADLINE_ENV,
    MAX_AGENTS_ENV,
    SLOT_DIR_ENV,
    AgentSlots,
    SlotPoolError,
    SlotTimeout,
    job_deadline,
)


def test_leases_are_exclusive_and_released(tmp_path):
    slots = AgentSlots(tmp_path, limit=2, poll_s=0.01)
    with slots.lease("first") as one, slots.lease("second") as two:
        assert {one.slot, two.slot} == {0, 1}
        assert (tmp_path / "agent-0.lock").read_text().strip() in {"first", "second"}
        with pytest.raises(SlotTimeout):
            with slots.lease("third", deadline=time.time() + 0.05):
                pass
    # Both descriptors are closed, so the pool is free again.
    with slots.lease("fourth") as again:
        assert again.slot in {0, 1}
    again.release()  # releasing a real lease twice must stay quiet


def test_released_slot_is_reused_by_the_next_waiter(tmp_path):
    slots = AgentSlots(tmp_path, limit=1, poll_s=0.01)
    with slots.lease("holder"):
        assert (tmp_path / "agent-0.lock").exists()
    with slots.lease("next") as lease:
        assert lease.slot == 0


def test_no_slot_directory_means_no_cap(tmp_path, monkeypatch):
    monkeypatch.delenv(SLOT_DIR_ENV, raising=False)
    slots = AgentSlots.from_environment()
    assert not slots.enabled
    with slots.lease("anything") as lease:
        assert lease.slot == -1
    lease.release()  # idempotent


def test_environment_configures_the_pool(tmp_path, monkeypatch):
    monkeypatch.setenv(SLOT_DIR_ENV, str(tmp_path))
    monkeypatch.setenv(MAX_AGENTS_ENV, "8")
    slots = AgentSlots.from_environment()
    assert slots.enabled and slots.limit == 8
    monkeypatch.setenv(MAX_AGENTS_ENV, "not-a-number")
    assert AgentSlots.from_environment().limit == 8


def test_job_deadline_is_optional_and_validated(monkeypatch):
    monkeypatch.delenv(DEADLINE_ENV, raising=False)
    assert job_deadline() is None
    monkeypatch.setenv(DEADLINE_ENV, "1700000000")
    assert job_deadline() == 1700000000
    monkeypatch.setenv(DEADLINE_ENV, "later")
    assert job_deadline() is None


def test_slot_files_are_the_only_shared_state(tmp_path):
    slots = AgentSlots(tmp_path, limit=1, poll_s=0.01)
    with slots.lease("paper=paper-1 phase=audit"):
        assert (tmp_path / "agent-0.lock").read_text().strip() == "paper=paper-1 phase=audit"
    assert list(Path(tmp_path).glob("*.lock")) == [tmp_path / "agent-0.lock"]


def test_a_read_only_pool_is_used_without_writing(tmp_path):
    # The cluster mounts the pool read-only; flock does not need write access.
    slots = AgentSlots(tmp_path, limit=2, poll_s=0.01)
    slots.prepare()
    for path in tmp_path.glob("*.lock"):
        path.chmod(0o444)
    tmp_path.chmod(0o555)
    if os.geteuid() == 0:  # pragma: no cover - root ignores the mode
        pytest.skip("root can write to a read-only directory")
    try:
        read_only = AgentSlots(tmp_path, limit=2, poll_s=0.01)
        read_only.prepare()  # must not need to write
        with read_only.lease("paper=paper-1 phase=audit") as lease:
            assert lease.slot in {0, 1}
        # Nothing was rewritten: the owner header is only written when we may.
        assert (tmp_path / "agent-0.lock").read_text() == ""
    finally:
        tmp_path.chmod(0o755)


def test_a_missing_slot_file_in_a_read_only_pool_is_a_clear_error(tmp_path):
    tmp_path.chmod(0o555)
    if os.geteuid() == 0:  # pragma: no cover - root ignores the mode
        pytest.skip("root can write to a read-only directory")
    try:
        with pytest.raises(SlotPoolError, match="launcher must create"):
            AgentSlots(tmp_path, limit=2).prepare()
    finally:
        tmp_path.chmod(0o755)


def test_full_pool_queues_instead_of_failing(tmp_path, caplog):
    import logging

    slots = AgentSlots(tmp_path, limit=1, poll_s=0.01)
    with slots.lease("first"):
        with caplog.at_level(logging.INFO, logger="openauditowl.slots"):
            with pytest.raises(SlotTimeout):
                with slots.lease("second", deadline=time.time() + 0.05):
                    pass
    assert any("Queued for an agent slot" in record.getMessage() for record in caplog.records)
