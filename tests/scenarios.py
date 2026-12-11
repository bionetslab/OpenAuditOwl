from pathlib import Path

from openauditowl.config import ModelSettings, ReviewConfig
from openauditowl.phases.union import render_report

from .conftest import audit_report, finding_row
from .support import SUBMIT, replay

SEED_ROW = finding_row(
    "no-seed",
    category="methodology",
    title="No seed",
    claim="Training uses no seed",
    file="code/repo/train.py",
    line_start=1,
    line_end=2,
)
SEED_REPORT = audit_report(SEED_ROW)
EVAL_REPORT = audit_report("missing-evaluation")

VERIFY_KEEP_ALL = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='Evidence checked', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""

VERIFY_FOLD = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
rows = {row['id']: dict(row) for row in data['findings']}
keep, duplicate = sorted(rows)
rows[keep].update(verdict='keep', reason='Evidence checked', changed='nothing')
rows[duplicate].update(
    verdict='reject',
    reason=f'duplicate of {keep}: same missing entrypoint',
    changed='duplicate',
    duplicate_of=keep,
)
Path('findings_verified.json').write_text(json.dumps({'findings': list(rows.values())}))
PY"""

VERIFY_LOWER = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='Evidence checked', changed='nothing')
    if row['id'].endswith('missing-evaluation'):
        row.update(verdict='lowered', severity='low', changed='severity high to low')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""

VERIFY_REJECT = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='reject', reason='Not reproducible: no evaluation entrypoint', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""

RESTORE_SEVERITY = """python - <<'PY'
import json
from pathlib import Path
data = json.loads(Path('findings.json').read_text())
for row in data['findings']:
    row.update(verdict='keep', reason='Headline conclusion affected', changed='nothing')
Path('findings_verified.json').write_text(json.dumps(data))
PY"""

MALFORMED_YAML_REPORT = """# Audit — paper

## Traceability
| Paper artefact | Repo location | Status |
|---|---|---|
| Table 1 | none | MISSING |

## missing
```yaml finding
id: [unclosed
category: missing
```

## bug
None

## difference
None

## methodology
None

## Scoreboard
| Category | # findings | Max severity | Note |
|---|---|---|---|
| missing | 1 | high | |

## Top take-aways
- Missing evaluation

## Items that genuinely look fine
- Training is documented

## Open questions for the authors
- Where is evaluation?
"""


def merged_report(path: Path, *rows) -> str:
    """A merged report to hand the verifier, rendered by the host's own renderer."""
    path.write_text(render_report({"audit": "paper", "findings": list(rows)}), encoding="utf-8")
    return f"cp {path} audit.md"


def fixed_report(path: Path, *rows) -> str:
    """A correct report to hand the verifier in the corrective turn."""
    return merged_report(path, *rows)


def arm_reports(reports: dict[str, str]) -> str:
    """One replayed command that writes a different report per arm.

    Both arms replay the same command, which is the point: they get the same
    prompt and the same model. They differ only by their private sandbox, so the
    fixture branches on ``$HOME`` exactly like a real arm would differ only by what
    it happened to find.
    """
    return f"""python - <<'PY'
import os
from pathlib import Path
reports = {reports!r}
Path("audit.md").write_text(reports[Path(os.environ["HOME"]).parent.name])
PY"""


def build_config(arm_command: str, verdicts: str, *, report: str | None = None) -> ReviewConfig:
    commands = [verdicts] + ([report] if report else []) + [SUBMIT]
    return ReviewConfig(
        audit_arms=2,
        audit_model=replay(arm_command, SUBMIT),
        verifier_model=replay(*commands),
    )


def queued_verifier() -> ModelSettings:
    return ModelSettings(
        model_name="fixture",
        model_class="tests.support.QueuedReplayModel",
        model_kwargs={},
    )
