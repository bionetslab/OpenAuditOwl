"""Bind mini-swe-agent's noninteractive loop to one phase workspace.

This module owns the agent loop and its prompt/observation templates. Everything
about the filesystem an agent sees lives in :mod:`openauditowl.environment`.
"""

from __future__ import annotations

import logging
import os
import re
import shlex
from pathlib import Path

os.environ.setdefault("MSWEA_SILENT_STARTUP", "1")

from minisweagent.agents.default import DefaultAgent
from minisweagent.models import get_model

from .config import Limits, ModelSettings, ReviewConfig
from .environment import SUBMIT_COMMAND, AgentSandbox, create_environment
from .findings import report_scaffold

logger = logging.getLogger(__name__)

TOOLS = Path(__file__).resolve().parent

# Stricter than mini-swe-agent's DEFAULT_MULTIMODAL_REGEX, which matches any
# `<MSWEA_MULTIMODAL_CONTENT>` block. That marker syntax appears verbatim in this
# package's own source (pdf_tools.py, runtime.py); if the agent reads such a file,
# the default regex turns the source text into a bogus image whose "URL" is not a
# real data: URL, and the server rejects the whole request (400). Require a real
# `data:image/...;base64,` payload of at least 64 chars, so only genuine rendered
# images expand.
MULTIMODAL_REGEX = (
    r"(?s)<MSWEA_MULTIMODAL_CONTENT><CONTENT_TYPE>(image_url)</CONTENT_TYPE>"
    r"(data:image/[A-Za-z0-9.+-]+;base64,[A-Za-z0-9+/=\s]{64,})</MSWEA_MULTIMODAL_CONTENT>"
)

FORMAT_ERROR = (
    "Your previous reply did not contain a usable bash action. Every reply must be one bash "
    "tool call with a `command` argument (or one fenced `mswea_bash_command` block if tool "
    "calls are unavailable).\n"
    f"If the phase artifact is already written, reply with one bash tool call: `{SUBMIT_COMMAND}`.\n"
    "Consecutive format error: {{attempt|default('?')}}.\n"
    "Your malformed reply was:\n---\n{{reply|default('(not captured)')}}\n---\n"
    "Parser detail: {{error}}"
)


def phase_kind(phase: str) -> str:
    """``audit``, ``audit2``, ``audit3`` … all run the audit contract."""
    return "audit" if phase.startswith("audit") else phase


def artifacts_for(kind: str, arms: int = 1) -> tuple[str, ...]:
    """Files a phase must have written before its submission is accepted."""
    if kind == "audit":
        return ("audit.md",)
    if kind == "verify" and arms > 1:
        return ("findings_verified.json", "audit.md")
    return ("findings_verified.json",)


SYSTEM = """You audit scientific papers against released code. Follow the supplied audit/verification
instructions systematically. Use bash to inspect evidence, run Python, and create reports and check scripts.
Run Python checks with `python _audit_code/check_name.py` or `python _verifier_code/check_name.py`.
Do not edit author code or original audit evidence. Never ask for interactive confirmation.
Run checks directly in the provided execution environment. Do not start nested containers
with Docker, Apptainer, or Singularity; the job launcher provisions the environment.
Each command runs in a fresh shell; use explicit working directories. Set an absolute workspace
path (W={WORKSPACE}) at the top of each command, `mkdir -p` any output directory
before writing into it, and after writing a check script run `python -m py_compile <file>`,
fixing any error before you execute it. Keep terminal output focused.
Work only in the current workspace ({WORKSPACE}) and in `$HOME`; other phase directories are
not yours. Never write into shared locations such as /opt, /usr, or /tmp itself.
An `evidence_catalog.md` in the workspace lists every code file's symbols, every dataset's
shape/columns, and every notebook's cells; consult it before re-reading large files.
For a job that takes minutes (training, evaluation), start it in the background and BLOCK on it
instead of polling: `python {TOOLS}/wait_for.py --pid $PID --timeout 1500` (or
`--log /tmp/job.log --until DONE`). Do not use `sleep N` polling loops.
Every action is one bash tool call with a `command` argument. If a reply is rejected because it
contains no tool call, emit exactly one fenced `mswea_bash_command` block instead; that fallback
is executed as the action.
Submitting (`openauditowl submit`) is refused until the phase's required output file exists in
the working directory, so write it before you try to finish.
INSTALLING PACKAGES. A scientific stack is preinstalled (numpy, scipy, pandas, scikit-learn,
matplotlib, seaborn, statsmodels, h5py, networkx, biopython, pysam, scanpy, anndata,
scikit-image, opencv, ...) and importable read-only; check first with `python -c "import X"`.
Install extra Python packages directly with `pip install <pkg==version>` (or
`uv pip install <pkg==version>`): they land in your private environment and persist for this
phase. New console scripts are on PATH. For non-Python or bioconda CLI tools use conda/mamba
(no root needed): `conda create -y -p "$HOME/bioenv" -c conda-forge -c bioconda <tool>` then
`$HOME/bioenv/bin/<tool>`. Pin versions when the paper pins them. Outbound HTTPS uses the job
proxy; localhost is direct. For TensorFlow 2.15/2.16 install the matching tf-keras and set
TF_USE_LEGACY_KERAS=1. Only if the Python environment is not writable, fall back to
`uv venv "$HOME/penv" && uv pip install --python "$HOME/penv/bin/python" <pkg>` and call that python.
Finish only after the required artifacts exist, with a standalone bash action:
openauditowl submit
"""
MULTI_ARM_NOTE = """
Several independent audits of this paper may run in this container at the same time.
Your HOME, TMPDIR and Python environment are private to you, so `pip install` and files
written under `$HOME` cannot disturb another audit. Never assume another agent's files,
processes or installed packages are yours.
"""

_OBS_MAX_CHARS = int(os.environ.get("REVIEW_OBS_MAX_CHARS", "8000"))
_OBS_HALF_CHARS = _OBS_MAX_CHARS // 2
_OBS_HEAD = """{% if output.exception_info %}<exception>{{output.exception_info}}</exception>{% endif %}
<returncode>{{output.returncode}}</returncode>
"""


def _observation_template(keep_multimodal: bool) -> str:
    # Image tags must reach multimodal expansion intact; clipping base64 breaks PDF
    # reading. When vision is disabled there is no expansion, so the marker must NOT
    # bypass the cap: one rendered page is hundreds of KB of base64.
    guard = "'<MSWEA_MULTIMODAL_CONTENT>' in output.output or " if keep_multimodal else ""
    return (
        _OBS_HEAD
        + "{% if "
        + guard
        + "output.output|length <= "
        + str(_OBS_MAX_CHARS)
        + " %}\n"
        + "{{output.output}}\n"
        + "{% else %}\n"
        + "Output truncated. Use targeted reads or redirect to a file.\n"
        + "{{output.output[:"
        + str(_OBS_HALF_CHARS)
        + "]}}\n"
        + "... {{output.output|length - "
        + str(_OBS_MAX_CHARS)
        + "}} characters omitted ...\n"
        + "{{output.output[-"
        + str(_OBS_HALF_CHARS)
        + ":]}}\n"
        + "{% endif %}"
    )


OBSERVATION = _observation_template(keep_multimodal=True)
OBSERVATION_NO_MULTIMODAL = _observation_template(keep_multimodal=False)


def render_system(workspace: Path | None = None, *, arms: int = 1) -> str:
    system = SYSTEM.replace("{TOOLS}", shlex.quote(str(TOOLS)))
    if workspace is not None:
        system = system.replace("{WORKSPACE}", str(workspace))
    if arms > 1:
        system += MULTI_ARM_NOTE
    return system


HTML_COMMENT = re.compile(r"<!--.*?-->[ \t]*\n?", re.DOTALL)


def strip_comments(text: str) -> str:
    """Drop every HTML comment, so license headers and maintainer notes never reach the agent."""
    return HTML_COMMENT.sub("", text).lstrip("\n")


def read_prompt(name: str) -> str:
    return strip_comments((TOOLS / "prompts" / name).read_text(encoding="utf-8"))


def task_prompt(kind: str, name: str, vision: bool, *, arms: int = 1) -> str:
    prompt = read_prompt("audit_prompt.md" if kind == "audit" else "verifier_prompt.md")
    prompt = prompt.replace("{TOOLS}", shlex.quote(str(TOOLS))).replace("{AUDIT_NAME}", shlex.quote(name))
    if kind == "audit":
        prompt += "\n\nFinding schema (authoritative):\n" + read_prompt("findings_schema.md")
        prompt += (
            "\nA report skeleton is provided as `audit_template.md`; copy it to `audit.md` and fill "
            "every section instead of rebuilding the structure. Before submitting, run "
            "`openauditowl check-report audit.md` and fix every reported error.\n"
        )
    if kind == "verify" and arms > 1:
        prompt += "\n" + read_prompt("union_verifier.md")
    if kind == "escalate":
        prompt += """\nESCALATION PASS: findings.json contains ONLY original findings whose first-pass verdict
was lowered or reject. prior_verdicts.json contains those first-pass judgments. Rejudge independently
against the ORIGINAL grades and evidence; you may restore keep, confirm reject, or lower original grades.
Write findings_verified.json containing exactly this subset. The host merges it with unchanged keep entries.
"""
        if arms > 1:
            prompt += (
                "This review ran several audit arms. Besides `_audit_code/`, the other arms' check "
                "scripts are read-only under `_audit_code_2/`, `_audit_code_3/`, ... .\n"
            )
    prompt += f"\nAudit namespace: {name}.\n"
    if vision:
        # OBACHT: the engine substitutes {TOOLS} before this block is appended,
        # so the literal placeholder ships here. Replacing it changes the prompt.
        prompt += """\nVISION ENABLED: you can render PDF pages as images and inspect figures, plots,
tables, and equations visually with `python {TOOLS}/pdf_tools.py image paper.pdf <page>` (add
`--dpi 150` for small text/axis labels; max 200). Use page images ONLY when text is insufficient
(tables, plots, microscopy panels, ambiguous equations); prefer `pdf_tools.py text` otherwise.
Render ONE page per command and re-read an image before citing a value; rendered pages stay in your
context for the rest of the run (only the most recent few are kept), so do not re-render the same
page or batch-render many pages.
"""
    else:
        prompt += """\nVISION DISABLED: PDF text pages are available, but page images cannot be viewed by this model.
Do not run `pdf_tools.py image` (it emits a large base64 blob that only wastes context); use
`pdf_tools.py text paper.pdf <page>` or grep paper_text.txt instead. Do not claim to inspect
figures or visually ambiguous equations/tables. Mark those unverified and file questions;
verification that requires visual evidence must reject with reason cannot-verify.
"""
    return prompt


def _model_config(config: ReviewConfig, model: ModelSettings) -> dict:
    model_config = model.model_dump() | {
        "observation_template": OBSERVATION if config.vision else OBSERVATION_NO_MULTIMODAL,
        "format_error_template": FORMAT_ERROR,
    }
    if config.vision:
        model_config["multimodal_regex"] = MULTIMODAL_REGEX
    return model_config


def _agent(
    config: ReviewConfig,
    *,
    model: ModelSettings,
    directory: Path,
    work: Path,
    links: dict[str, Path],
    sandbox: AgentSandbox,
    artifacts: tuple[str, ...],
    arms: int,
    limits: Limits | None,
    transcript: str,
) -> DefaultAgent:
    return DefaultAgent(
        get_model(config=_model_config(config, model)),
        create_environment(config, work=work, links=links, artifacts=artifacts, sandbox=sandbox),
        system_template=render_system(work, arms=arms),
        instance_template="{{task}}",
        output_path=directory / transcript,
        **(limits or config.limits).model_dump(),
    )


def run_feedback_turn(
    config: ReviewConfig,
    *,
    phase: str,
    model: ModelSettings,
    directory: Path,
    links: dict[str, Path],
    sandbox: AgentSandbox,
    artifacts: tuple[str, ...],
    arms: int,
    limits: Limits | None,
    message: str,
    turn: int,
) -> dict:
    """One bounded corrective turn in the phase's existing workspace.

    The verifier wrote a report that disagrees with its sidecar; handing it the
    exact diff is cheaper and better than replacing its prose. The turn is a fresh
    agent conversation (new transcript, its own limits) but the same workspace,
    sandbox and artifact gate, so it can fix the report and nothing else.
    """
    work = directory / "work"
    transcript = f"trajectory-feedback-{turn}.json"
    (directory / f"task-feedback-{turn}.md").write_text(message, encoding="utf-8")
    agent = _agent(
        config,
        model=model,
        directory=directory,
        work=work,
        links=links,
        sandbox=sandbox,
        artifacts=artifacts,
        arms=arms,
        limits=limits,
        transcript=transcript,
    )
    logger.info("feedback_turn_start phase=%s turn=%d chars=%d", phase, turn, len(message))
    result = agent.run(message)
    logger.info(
        "feedback_turn_end phase=%s turn=%d exit_status=%s calls=%d cost=%.4f",
        phase,
        turn,
        result.get("exit_status"),
        agent.n_calls,
        agent.cost,
    )
    return {
        "exit_status": result.get("exit_status"),
        "cost": agent.cost,
        "model_calls": agent.n_calls,
    }


def run_phase(
    config: ReviewConfig,
    *,
    phase: str,
    kind: str,
    model: ModelSettings,
    directory: Path,
    prompt: str,
    links: dict[str, Path],
    sandbox: AgentSandbox,
    arms: int,
    limits: Limits | None = None,
) -> dict:
    """Run one agent to submission in ``directory/work`` and return its stats."""
    work = directory / "work"
    work.mkdir(parents=True)
    if kind == "audit":
        template = work / "audit_template.md"
        if not template.exists():
            template.write_text(report_scaffold(), encoding="utf-8")
    artifacts = artifacts_for(kind, arms)
    agent = _agent(
        config,
        model=model,
        directory=directory,
        work=work,
        links=links,
        sandbox=sandbox,
        artifacts=artifacts,
        arms=arms,
        limits=limits,
        transcript="trajectory.json",
    )
    (directory / "task.md").write_text(prompt, encoding="utf-8")
    logger.info(
        "agent_start phase=%s model=%s vision=%s artifacts=%s",
        phase,
        model.model_name,
        config.vision,
        ",".join(artifacts) or "-",
    )
    result = agent.run(prompt)
    exit_status = result.get("exit_status")
    # The model can stop without submitting after writing the artifact: out of
    # steps, out of wall time, or stuck in a format-error loop. The validator is
    # the authority on whether the artifact is usable, so accept any exit status
    # when every required artifact is on disk and keep `recovered_from` visible.
    recovered = exit_status != "Submitted" and bool(artifacts) and all((work / name).exists() for name in artifacts)
    if exit_status != "Submitted" and not recovered:
        raise RuntimeError(f"{phase} stopped without submission: {exit_status}")
    logger.info(
        "agent_finished phase=%s exit_status=%s recovered=%s calls=%d cost=%.4f",
        phase,
        exit_status,
        recovered,
        agent.n_calls,
        agent.cost,
    )
    stats = {"exit_status": exit_status, "cost": agent.cost, "model_calls": agent.n_calls}
    if recovered:
        stats["recovered_from"] = exit_status
        stats["exit_status"] = "Submitted"
    return stats
