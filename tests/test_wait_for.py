import subprocess
import sys
import threading

import pytest

from openauditowl.wait_for import main


def test_wait_for_requires_a_target():
    with pytest.raises(SystemExit):
        main([])


def test_wait_for_returns_when_process_exits():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(0.3)"])
    try:
        assert main(["--pid", str(process.pid), "--timeout", "10", "--interval", "0.05", "--quiet"]) == 0
    finally:
        process.wait()


def test_wait_for_times_out():
    process = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(10)"])
    try:
        assert main(["--pid", str(process.pid), "--timeout", "0.3", "--interval", "0.05", "--quiet"]) == 124
    finally:
        process.kill()
        process.wait()


def test_wait_for_until_marker_in_log(tmp_path):
    log = tmp_path / "job.log"
    log.write_text("working\n")

    def finish() -> None:
        log.write_text("working\nDONE\n")

    timer = threading.Timer(0.2, finish)
    timer.start()
    try:
        code = main(["--log", str(log), "--until", "DONE", "--timeout", "10", "--interval", "0.05", "--quiet"])
        assert code == 0
    finally:
        timer.cancel()


def test_wait_for_reads_only_the_log_tail(tmp_path):
    # The marker sits just outside the 64 KiB window; scanning the whole file
    # would return immediately and hide unbounded reads of a huge log.
    log = tmp_path / "job.log"
    log.write_text("MARK" + "x" * (64 * 1024))
    code = main(["--log", str(log), "--until", "MARK", "--timeout", "0.3", "--interval", "0.05", "--quiet"])
    assert code == 124
