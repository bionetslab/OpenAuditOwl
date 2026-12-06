"""Agent workspaces: what an agent may see, and the private sandbox it sees it from."""

from __future__ import annotations

import hashlib
import logging
import os
import shutil
import site as site_module
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Mapping

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

from minisweagent.environments.local import LocalEnvironment, LocalEnvironmentConfig
from minisweagent.environments.local import _run as run_shell
from minisweagent.exceptions import Submitted

from .slots import HOST_ONLY_ENV

logger = logging.getLogger(__name__)

SUBMIT_MARKER = "COMPLETE_TASK_AND_SUBMIT_FINAL_OUTPUT"
SUBMIT_COMMAND = "openauditowl submit"
NOT_SUBMITTED = f"NOT SUBMITTED: run exactly `{SUBMIT_COMMAND}` as its own command, with no other command attached."
VENV_TIMEOUT_S = 300
SANDBOX_DIRS = (
    "home",
    "tmp",
    "cache",
    "config",
    "data",
    "pip-cache",
    "uv-cache",
    "hf",
    "torch",
    "mpl",
    "conda-envs",
    "conda-pkgs",
)


def agent_root() -> Path:
    """Base directory for agent sandboxes.

    Every review container gets its own ``<base>/<run>`` tree because Apptainer
    binds the host's ``/tmp`` into each container: without the run component, two
    papers auditing at the same time would share the ``audit`` sandbox and its venv.
    """
    configured = os.environ.get("REVIEW_AGENT_ROOT")
    return Path(configured) if configured else Path(tempfile.gettempdir()) / "openauditowl-agents"


def run_sandbox_root(paper: Path, output: Path) -> Path:
    """The sandbox base of one run, unique inside a shared container.

    Apptainer mounts the run directory at ``/outputs`` in every container, so
    ``output.name`` is the same for every paper on a node. The paper name is what
    separates concurrent reviews that share the host's ``/tmp``; the digest keeps
    two local runs of the same paper apart.
    """
    digest = hashlib.sha256(str(Path(output).resolve()).encode("utf-8")).hexdigest()[:8]
    return agent_root() / f"{Path(paper).name}-{digest}"


class AgentSandbox:
    """Private HOME/TMPDIR/caches/venv for one agent inside a shared container.

    The venv is created from the image's base interpreter and inherits the
    application environment through a ``.pth`` file: the preinstalled scientific
    stack stays importable read-only, while anything the agent installs lands in
    its own ``site-packages`` and shadows the shared copy for that agent only.
    """

    def __init__(self, root: Path) -> None:
        self.root = Path(root)
        self.private = True

    @classmethod
    def for_phase(cls, phase: str, base: Path | None = None) -> "AgentSandbox":
        return cls((Path(base) if base is not None else agent_root()) / phase)

    @property
    def venv(self) -> Path:
        return self.root / "venv"

    @property
    def python(self) -> Path:
        return self.venv / "bin" / "python"

    def prepare(self) -> None:
        started = time.monotonic()
        for name in SANDBOX_DIRS:
            (self.root / name).mkdir(parents=True, exist_ok=True)
        venv = self._ensure_venv()
        logger.info(
            "sandbox_prepared root=%s private=%s venv=%s elapsed_ms=%d",
            self.root,
            self.private,
            venv,
            (time.monotonic() - started) * 1000,
        )

    def env(self) -> dict[str, str]:
        root = self.root
        values = {
            "HOME": str(root / "home"),
            "TMPDIR": str(root / "tmp"),
            "XDG_CACHE_HOME": str(root / "cache"),
            "XDG_CONFIG_HOME": str(root / "config"),
            "XDG_DATA_HOME": str(root / "data"),
            "PIP_CACHE_DIR": str(root / "pip-cache"),
            "UV_CACHE_DIR": str(root / "uv-cache"),
            "HF_HOME": str(root / "hf"),
            "TORCH_HOME": str(root / "torch"),
            "MPLCONFIGDIR": str(root / "mpl"),
            "NUMBA_CACHE_DIR": str(root / "cache" / "numba"),
            "CONDA_ENVS_PATH": str(root / "conda-envs"),
            "CONDA_PKGS_DIRS": str(root / "conda-pkgs"),
        }
        if self.private and self.python.exists():
            values["VIRTUAL_ENV"] = str(self.venv)
            values["PATH"] = f"{self.venv / 'bin'}{os.pathsep}{os.environ.get('PATH', '')}"
        return values

    def _ensure_venv(self) -> str:
        if self.python.exists():
            return "reused"
        base = Path(sys.base_prefix) / "bin" / "python3"
        if not base.exists():
            base = Path(sys.executable)
        command = (
            [shutil.which("uv"), "venv", "--python", str(base), str(self.venv)]
            if shutil.which("uv")
            else [str(base), "-m", "venv", str(self.venv)]
        )
        try:
            subprocess.run(command, check=True, capture_output=True, timeout=VENV_TIMEOUT_S)
        except (OSError, subprocess.SubprocessError) as exc:
            # Degrade, never fail: the arm still gets a private HOME and caches.
            logger.warning("Cannot create a private venv at %s (%s); sharing site-packages", self.venv, exc)
            shutil.rmtree(self.venv, ignore_errors=True)
            self.private = False
            return "unavailable"
        self._inherit_application_stack()
        return "created"

    def _inherit_application_stack(self) -> None:
        """Append the application site-packages behind the venv's own via ``.pth``."""
        target = self.venv / "lib" / f"python{sys.version_info[0]}.{sys.version_info[1]}" / "site-packages"
        target.mkdir(parents=True, exist_ok=True)
        inherited = [Path(path) for path in site_module.getsitepackages() if Path(path).is_dir()]
        inherited = [path for path in inherited if path.resolve() != target.resolve()]
        if not inherited:
            logger.warning("venv_unavailable venv=%s reason=no_application_stack", self.venv)
            self.private = False
            return
        (target / "_inherited-stack.pth").write_text("".join(f"{path}\n" for path in inherited), encoding="utf-8")


def paper_links(paper: Path) -> dict[str, Path]:
    """Inputs every phase sees, in the workspace root."""
    links = {
        "paper.pdf": paper / "paper.pdf",
        "paper_text.txt": paper / "paper_text.txt",
        "code": paper / "code",
    }
    for name in (
        "supplement.pdf",
        "metadata.txt",
        "code_links.txt",
        "fetch_manifest.json",
        "repo_provenance.json",
    ):
        path = paper / name
        if path.exists():
            links[name] = path
    return links


def evidence_links(work: Path, *, prefix: str = "") -> dict[str, Path]:
    """Evidence a completed phase hands to the next one."""
    links: dict[str, Path] = {}
    for name in ("audit.md", "findings.json", "_audit_code", "prior_verdicts.json"):
        path = work / name
        if path.exists():
            links[f"{prefix}{name}"] = path
    return links


def create_environment(
    config,
    *,
    work: Path,
    links: Mapping[str, Path],
    artifacts: tuple[str, ...],
    sandbox: AgentSandbox,
) -> ArtifactGatedEnvironment:
    linked = []
    for name, target in links.items():
        link = work / name
        if link.is_symlink() or link.exists():
            continue
        link.symlink_to(target, target_is_directory=target.is_dir())
        linked.append(name)
    logger.debug("workspace_linked work=%s links=%s", work, ",".join(sorted(linked)) or "-")
    env = {
        "PAGER": "cat",
        "GIT_TERMINAL_PROMPT": "0",
        "PYTHONDONTWRITEBYTECODE": "1",
    }
    env.update(sandbox.env())
    return ArtifactGatedEnvironment(
        cwd=str(work),
        timeout=config.command_timeout,
        required_artifacts=artifacts,
        env=env,
    )


class ArtifactGatedEnvironmentConfig(LocalEnvironmentConfig):
    required_artifacts: tuple[str, ...] = ()


class ArtifactGatedEnvironment(LocalEnvironment):
    """Refuse the submit marker until the phase's required artifacts exist.

    Instead of exiting with an incomplete artifact set, the missing-file message is
    returned as the command output (an observation), so the agent keeps working and
    is told exactly which file to write.

    It also runs commands without the runtime's own environment. ``LocalEnvironment``
    merges ``os.environ`` into every command, so the slot pool, the job deadline and
    the sandbox root would otherwise be visible (and addressable) from the agent's
    shell. Those handles belong to the runtime, not to the agent.
    """

    def __init__(self, *, required_artifacts: tuple[str, ...] = (), **kwargs):
        super().__init__(
            config_class=ArtifactGatedEnvironmentConfig,
            required_artifacts=tuple(required_artifacts),
            **kwargs,
        )

    def execute(self, action: dict, cwd: str = "", *, timeout: int | None = None) -> dict:
        """Run one command with the runtime's environment removed (parent body, 2.4.6)."""
        env = {key: value for key, value in os.environ.items() if key not in HOST_ONLY_ENV}
        env.update(self.config.env)
        command = action.get("command", "")
        directory = cwd or self.config.cwd or os.getcwd()
        try:
            result = run_shell(command, directory, env, timeout or self.config.timeout)
            output = {"output": result.stdout, "returncode": result.returncode, "exception_info": ""}
        except Exception as exc:
            raw = getattr(exc, "output", None)
            if isinstance(raw, bytes):
                raw = raw.decode("utf-8", errors="replace")
            output = {
                "output": raw or "",
                "returncode": -1,
                "exception_info": f"An error occurred while executing the command: {exc}",
                "extra": {"exception_type": type(exc).__name__, "exception": str(exc)},
            }
        self._check_finished(output)
        return output

    def _check_finished(self, output: dict) -> None:
        """Accept the submit marker only as the last non-empty line of stdout.

        Agents commonly append the marker to a check command
        (``... && openauditowl submit``); the phase is finished once the artifact
        exists, regardless of what the check printed before it.
        """
        lines = [line.strip() for line in output.get("output", "").splitlines() if line.strip()]
        if not lines:
            return
        if lines[-1] != SUBMIT_MARKER:
            if SUBMIT_MARKER in lines:
                # The agent printed the marker mid-command and believes it submitted.
                output["output"] = NOT_SUBMITTED
                output["returncode"] = 1
            return
        if output.get("returncode") != 0:
            output["output"] = f"NOT SUBMITTED: the command exited with {output.get('returncode')}. " + NOT_SUBMITTED
            output["returncode"] = 1
            return
        missing = [name for name in self.config.required_artifacts if not (Path(self.config.cwd) / name).exists()]
        if missing:
            output["output"] = (
                "Submission blocked: required artifact(s) missing: "
                + ", ".join(missing)
                + f". Create them in the current directory, then run `{SUBMIT_COMMAND}`."
            )
            output["returncode"] = 1
            return
        submission = "\n".join(lines[:-1])[-4000:]  # usually the agent's tally
        raise Submitted(
            {
                "role": "exit",
                "content": submission,
                "extra": {"exit_status": "Submitted", "submission": submission},
            }
        )
