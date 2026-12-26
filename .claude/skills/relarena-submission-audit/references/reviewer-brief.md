# Reviewer brief

Give each reviewer the code and the checklist, never the answer you expect: a reviewer
handed a conclusion tends to return it confirmed. Fill the angle brackets and paste one
lens.

```text
You are reviewing a RelArena-α submission for <lens>. RelArena-α benchmarks models
and systems on the 21 RelBench v1 entity tasks. Each run gets an inner split (fit on train, score on
val, database censored at the val cutoff) and an outer split (final fit on train, plus val
unless `refit_on_full_data` is off; predict test; database censored at the test cutoff).
Test labels are hidden.

Code to review:
- Submission checkout at <path> (PR head <sha>); diff against main: `git diff origin/main...HEAD`
- Pinned upstream <package>==<version>, unpacked at <scratch dir>; read it, do not install
  or run it from there
- PR description and comments: `gh pr view <n> --comments`; inline review comments:
  `gh api repos/PriorLabs/relarena/pulls/<n>/comments`

Rules: docs/adding-a-model.md, docs/tuning-regime.md, docs/temporal-validation.md, AGENTS.md.
Checklist: .claude/skills/relarena-submission-audit/SKILL.md, section(s) <sections>. Go
through every item.

Read only: no edits, no commits, nothing posted. Keep local runs small.

Report:
1. Findings, most severe first. Each: severity (blocker = leakage, task-specific rule or a
   contract violation; fix = a bug or a missing justification; note = worth knowing),
   file:line at the PR head, what it does, and how you verified it (code read, command
   output). Keep verified and suspected apart.
2. Checked and clean: every checklist item with no finding, with what you read or ran, so an
   empty finding list can be told apart from an unread item.
```

Lenses:

- **Generality** (sections 1 and 2): the full trigger table with firing counts per task and
  per database, the search space, tier cut-offs against `references/task-sizes.md`, thresholds.
- **Leakage** (section 3): every data path, the censoring equivalence run with its control,
  the transduction check, pinned downloads.
- **Packaging and runtime** (sections 4 and 5): pins against the lock, the wheel against its
  tag, licenses, docs, CI coverage of the extra, measured or estimated runtime and memory on
  the largest tasks.
