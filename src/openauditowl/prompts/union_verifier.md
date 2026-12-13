<!--
SPDX-FileCopyrightText: 2026 Simon Wittmann and the Biomedical Network Science Lab
SPDX-License-Identifier: CC-BY-4.0
-->

# MULTI-ARM VERIFICATION

This review ran **several independent audits of the same paper** with identical
instructions. Their reports are `audit-1.md`, `audit-2.md`, …; their check
scripts are linked read-only as `_audit_code/`, `_audit_code_2/`, …. The
`findings.json` in this workspace is the **union** of every audit, and each row
carries `sources`: the audits that reported it.

The audits overlap. The same defect is often reported once by one audit and once
or three times by another, with different IDs, different evidence anchors (a
`missing` row may cite each audit's own check output), and different grades. Your
job has three parts.

## 1. Verify every row

Do the check above, unchanged, for every row: open the cited evidence and assume
the finding is wrong until that spot proves it. A row's `sources` tells you which
audit produced it, not whether it is right.

## 2. Mark duplicates

When two rows describe the **same underlying defect**, keep the row whose
evidence proves it best and mark the other:

```json
"verdict": "reject",
"duplicate_of": "1234/no-evaluation-entrypoint",
"reason": "duplicate of 1234/no-evaluation-entrypoint: same missing entrypoint",
"changed": "duplicate"
```

`duplicate_of` is the surviving row's **full `id`, exactly as it appears in
`findings.json`** — prefix included. It is **not** `id_local`, and it is not a row
that is itself a duplicate.

| | value |
|---|---|
| wrong (bare slug) | `"duplicate_of": "no-evaluation-entrypoint"` |
| wrong (chained) | `"duplicate_of": "1234/other-duplicate"` |
| **right** | `"duplicate_of": "1234/no-evaluation-entrypoint"` |

The report fences below use the other form on purpose: their `id` is the bare
`id_local`. Keep the two apart — `duplicate_of` (full id) here, fence `id` (bare
slug) in `audit.md`.

Rules:

- A duplicate must be a real duplicate: same defect, same code or claim, same
  consequence. The same category is not enough, and two different defects in the
  same file (even at neighbouring lines) stay two rows.
- `duplicate_of` must name a row that survives your judgement (a row without
  `duplicate_of`). Never point at a row you rejected for its evidence, and never
  chain a duplicate to a duplicate.
- Folding is **not** a way to drop a finding you could not verify. An unverifiable
  row stays `reject` with `reason` starting `cannot-verify` and no `duplicate_of`.
- `candidate_duplicates.json` lists clusters produced by a text heuristic. Treat
  them as hints: check every pair, and fold pairs the heuristic missed if they
  really are duplicates. Never merge across categories.
- Every row of `findings.json` must still appear **exactly once** in
  `findings_verified.json` — as a survivor, or as a fold naming its survivor.

## 3. Write the merged report `audit.md`

The run publishes one report for all audits, so write it yourself:

- Copy the section structure of `audit-1.md` (`Traceability`, the four category
  sections, `Scoreboard`, `Top take-aways`, `Items that genuinely look fine`,
  `Open questions for the authors`).
- One YAML finding fence per **surviving** row: every row you did not fold,
  including the ones you rejected or lowered. Take each fence from the final
  `findings_verified.json` itself, byte for byte — if you lowered a row, the fence
  carries the lowered `severity`/`confidence`/`status`, not the arm's original.
  Never merge a folded row's text, evidence, `check_script` or `cross_refs` into
  the survivor, and never rewrite or invent a field. Do not add `verdict`,
  `reason`, `changed` or `duplicate_of` inside a fence.
- Folded rows appear nowhere in the report.
- The scoreboard counts, take-aways and open questions must agree with the fences.
- The run's `findings.json` is derived from this report by the host, and the host
  checks that the fences are exactly the surviving rows. If they are not, it
  replaces your report with a generated one, so match them carefully.

Generate the report **mechanically**, not by hand: read `findings_verified.json`,
drop every row that has `duplicate_of`, and emit one fence per remaining row. The
fence `id` is the row's `id_local` — the slug **without** the `<paper>/` prefix —
and the fence drops `verdict`, `reason`, `changed`, `duplicate_of`, `sources` and
`id_local`. A hand-assembled report is the most common reason the host rejects it:
one folded row left in, or one namespaced `id` such as `1234/foo`, is enough.

After writing it, run
`openauditowl check-report audit.md --against findings_verified.json`: it enforces
the headings and IDs and then compares every fence field with the sidecar, naming
each differing row and field. Fix every line it prints.

Write `findings_verified.json` and `audit.md` once, at the very end, then submit.
