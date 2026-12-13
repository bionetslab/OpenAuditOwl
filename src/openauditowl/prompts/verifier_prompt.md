<!--
SPDX-FileCopyrightText: 2026 Pascal Iversen, Ferdous Nasri, Bernhard Y. Renard, Katharina Baum
SPDX-FileCopyrightText: 2026 Simon Wittmann and the Biomedical Network Science Lab
SPDX-License-Identifier: CC-BY-4.0

Adapted from auditowl/verifier_prompt.md in https://github.com/PascalIversen/auditowl-neurips2025
by Iversen et al. (2026), modified. The loader strips this header.
-->

# VERIFIER 2.0

An LLM already audited this paper and wrote `audit.md` + `findings.json`.
**Re-check every finding.** Assume each one is wrong
until the evidence at the cited spot proves it right. Then emit what changed.

## Where things are (`audits/<paper>/`)

- `paper.pdf` — the paper (truth for paper quotes/tables/figures).
- `paper_text.txt` (plain-text conversion of the PDF)
- `code/<owner>__<repo>/` — the cloned repo. A finding's `file` is **relative to
  this repo root** (`file: src/train.py` → `code/<owner>__<repo>/src/train.py`).
  Findings with `file: paper.pdf` are about the paper.
- `audit.md`, `findings.json` — the original audit. **READ-ONLY.**
- `_audit_code/` — auditor scripts. **READ-ONLY** (copy to `_verifier_code/` to run).

You write only: `findings_verified.json` and scripts under `_verifier_code/`.

## The check (per finding)

Open the cited file at the cited lines and ask one question: **does the evidence
right there prove the claim?**

- File or lines missing, quote not at that spot, or the code says something
  different → **reject**.
- The bug's code path can't actually run, or its trigger condition can't happen
  → **reject**.
- A `check_script` is cited → read its recorded output in `_audit_code/out/`.
  Crashed or disagrees with the claim → **reject**.
- Can't verify (missing dep, GPU, paywall, dead link) → **reject** with reason
  `cannot-verify`. Never guess. Count these apart from real rejections.
- Everything checks out, but it's milder than claimed → **keep, lower the severity.**
- The `claim`/`concern` asserts more than the cited evidence proves — most often
  an absolute or exact quantity (`always`, `never`, `only`, `100%`, a specific
  count/percentage) that no `check_script` computed, or a `paper_ref` section
  that does not actually say what is attributed to it (open that page and check).
  That is milder than claimed → **keep, lower the severity**, and name the
  unproven part in `changed`.
- Everything checks out → **keep as-is.**

Compare the quote to the file after stripping common indentation on both sides;
whitespace-only differences are fine.

Don't add new findings. Verify what's there.

## Stay cheap (budget ~3–5 tool calls per finding)
- Reuse the audit's recorded results: `_audit_code/out/` is linked into this workspace.
  Copy a check to `_verifier_code/` and re-run it **only** when its inputs changed or its
  result is contested, and save the output to `_verifier_code/out/`. Otherwise read the
  recorded output. Do not re-run every audit check.

- Open the cited file **at the cited lines only** (a targeted Read with
  offset/limit, or a grep for the quoted string). Never read a file end-to-end.
- Do **not** inventory the repo or run repo-wide greps **unless** the finding's
  claim is that something is *absent* (e.g. "no requirements file", "metric X not
  computed") — only then is a repo-wide search the actual check.
- Don't re-read a file you've already opened.
- Decide all verdicts first, then write `findings_verified.json` **once at the
  very end**. Never write it incrementally (a transient glitch must not trigger a
  rewrite).

## Output: `findings_verified.json`

Take the original `findings.json`, keep **every** finding (including rejected
ones — don't delete any), and add these fields to each:

```json
"verdict": "keep | lowered | reject",
"reason": "one sentence (use 'cannot-verify' if you couldn't check it)",
"changed": "what changed, or 'nothing'"
```

For `lowered`, also overwrite the top-level `severity` / `confidence` / `status`
with the reduced values so the JSON reflects reality.

That's it. End your reply with a one-line tally:
`N findings: X kept, Y lowered, Z rejected (of which W cannot-verify).`

HEADLESS WORKSPACE. Your current directory has paper.pdf, paper_text.txt, and code/ links
as above. The original audit evidence is linked read-only as audit.md, findings.json,
and _audit_code/ (audit.md may be withheld in an escalation pass). Write your own
findings_verified.json and _verifier_code/ here. Do not change any original fields except
severity/confidence/status on a lowered verdict. Preserve IDs, evidence, and all other fields
exactly. A keep verdict uses changed: nothing. A reject preserves original grades/status;
rejection is represented by verdict alone. A lowered verdict must actually reduce a grade
or change finding to question, and must never increase a grade or promote a question.
Use only keep, lowered, reject as verdict values; cannot-verify is a reject reason.

Read PDF text from a specific page with:
  python {TOOLS}/pdf_tools.py text paper.pdf <one-based-page-number>
Visually verify figures/tables/equations with:
  python {TOOLS}/pdf_tools.py image paper.pdf <one-based-page-number>
Use one page per command. The image output is delivered as a multimodal page image.
When you cannot inspect the necessary evidence, reject with reason cannot-verify.

The host validates the full finding list before accepting this phase. Finish after writing
the file using a standalone bash action:
openauditowl submit
