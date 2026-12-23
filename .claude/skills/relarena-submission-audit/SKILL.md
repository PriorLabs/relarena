---
name: relarena-submission-audit
description: Audit a model or system submission to RelArena-α for benchmark overfitting (task-specific rules, size tiers, thresholds), leakage, the model/system contract, runtime and packaging. Use it to review a submission PR, or to check your own submission before you open one.
---

# Audit a RelArena-α submission

A submission adds a model or system under `packages/relarena/src/relarena/models/<name>/`,
or registers one from an external package. The rules live in the docs of the submission's
checkout: `docs/adding-a-model.md`, `docs/tuning-regime.md`,
`docs/temporal-validation.md`, `AGENTS.md`. This skill is the checklist; where it and the
docs differ, the docs win.

Contributors: run it on your own submission before you open the PR. Maintainers run it
before the reproduction run.

## Scope

- Judge what ships: the code in the PR and the dependencies it imports, at exactly the
  pinned versions. What the author keeps elsewhere is out of scope.
- Hill-climbing on RelArena-α is generally allowed: a change may be picked for its
  score. RelArena-α is small and has few splits, so its scores alone cannot catch
  overfitting, least of all with coding agents in the loop.
- Every change must therefore look general: it should give a similar uplift on similar,
  realistic tasks outside RelArena-α. Be sceptical of a change that looks good only on
  RelArena-α. The line is blurry; this is the design principle behind sections 1 and 2.
- Transductive methods are not allowed. A prediction must not depend on which other rows
  are in the table passed to `predict` (or `run`): no fitting, normalising or attending
  across those unlabeled rows.

## 1. Trigger table

List every discrete rule in the shipped path: the adapter, its recipes, and the pinned
upstream package where it holds the logic. Number the rows:

| # | Trigger | Action when it fires | Tasks fired (n/21, which) | Databases (n/7) |

- "Action" says in plain words what the rule does to features, targets or predictions.
- Count firings from the code first. If a count depends on data, ask the author for
  per-task activation or selection files. Report how many arms are selected on exactly one task.
- Red flags: rules or lookup tables keyed on dataset, task, table or column names; column
  roles picked by first match or alphabetical order; arbitrary cut-offs and fixed blend
  weights; checks that run for one task type only; compute settings keyed on task identity
  that change training; a different mechanism per size tier. The narrower the trigger and
  the more arbitrary the action, the more justification it needs.
- Cut-offs: a rule that fires on at most 2 of 21 tasks, or on only 1 of 7 databases, needs
  revision unless well argued in general terms. Exactly 3 tasks across at least 2 databases is
  borderline: flag it.
- Code the submission switches off still gets its own row if the pinned package ships it
  on by default.
- Model or system: feature engineering routed by task type, or internal selection over many
  arms, makes it a `RelArenaSystem`.

## 2. Search space, tiers and thresholds

- First check what `search_space` returns: a real space, a `fixed_grid`, or only
  `default_overrides` (one hard-coded config, possibly one per size tier).
- A preset is a single config chosen with the benchmark in view, so it must represent a
  size range. Tier cut-offs follow the size distribution: equal on a log scale, or about
  equal task counts. Small tiers are noisy and the easiest to overfit.
  [references/task-sizes.md](references/task-sizes.md) has the row counts of all 21 tasks.
- One mechanism across tiers and task types. Settings may vary with size as educated
  guesses. A rule for one task type needs comparable sensitivity for the others, or it goes.
- For a threshold: ask how it was chosen, prefer a coarse value, and ask for a wide sweep
  (for example 0.5 to 0.9). Judge its effect by rank or Elo, not by the raw metric.

## 3. Leakage

- Trace every data path. Nothing may read the raw RelBench cache, dataset or task getters,
  test labels, or rows past the phase boundary. Confirm that the scores the author reports
  come from the submitted adapter.
- Check the phase boundary with a small equivalence run: add rows after the split's
  cutoff; features and predictions must not change. Per-anchor censoring is optional
  (`docs/temporal-validation.md`). When a method claims it, run the same check per anchor:
  add rows at and after an anchor's time. Add a control row before the cutoff that the
  features must reach: it must change them, or the run proves nothing.
- Check transduction: predict a few rows alone and inside a larger table; the predictions
  must match within numerical tolerance.
- External downloads (weights, embeddings) must be pinned to a revision and carry no labels.
  Check pretraining memorisation of RelBench rows only when it is material.
- Mutation tests are optional. A weak test is a minor remark.
- Resubmission: check that the protocol did not change, and review the whole pinned package
  again, not only the diff. A fix to the reported paths can leave the same problem in paths
  outside the diff.

## 4. Runtime

- The whole run counts toward the limit, including the inner phase, preprocessing and a
  separate cache warmer (`docs/adding-a-model.md`, "Shared end-to-end runtime constraint").
- The recorded time is a lower bound. For a system, the leaderboard's `time_train_s` is
  `time_total`, the `run` call. For a model, it is the selected trial's inner fit plus the
  final fit; with a single default config, the final fit only. Preprocessing outside `run`
  and `fit` is not recorded.
- Expect about 12h per task. 24h is a ceiling for the largest tasks, not a target
  (`docs/tuning-regime.md`, "Current policy").
- Ask for measured end-to-end wall-clock, peak RAM and peak GPU memory on the largest tasks
  (see [references/task-sizes.md](references/task-sizes.md)), and whether this version is
  slower than the last.
- `time_limit` is honoured, or the model docs say why the training loop cannot stop safely.

## 5. Packaging and hygiene

- The method's own packages: exact PyPI pins, not git. The published wheel matches the
  audited tag.
- Other dependencies: before asking to drop or lower a pin, run real tasks on the lower
  version; prefer a floor.
- A pin that moves a shared dependency for every other model needs a reason.
- Vendored code: the upstream must exist and be public; otherwise it is the author's own
  code ([references/precedents.md](references/precedents.md)). New licenses classify through
  `workflows/audit_licenses.py`.
- Moving model logic into the author's package is encouraged, not required. RelArena keeps
  the wiring (data conversion, phases and deadlines, registration), or the model registers
  through the "External model packages" entry point.
- Model docs in `docs/models/<name>.md` say how the method works, how to run it and what
  hardware it needs. No marketing, no open questions.
- No code without a caller.
- CI installs the model's extra. Otherwise its tests skip silently.

## Running the audit

- Run three read-only reviewers, one per lens in
  [references/reviewer-brief.md](references/reviewer-brief.md).
- Verify every finding yourself before it goes into the report.
- Earlier rulings on submissions are in [references/precedents.md](references/precedents.md).
  Cite them, and the docs, with permalinks at a commit.

## Report

- A short verdict, the numbered trigger table, and the asks grouped as **before
  reproduction**, **before merge** and **minor (no action needed)**. Evidence goes in
  collapsed sections. Name the commit you checked.
- Each ask is short and understandable without context. Leave out reassurances ("nothing is
  keyed on names").
- No code-style or simplification remarks.
- Answer the author's questions from the docs. Flag what the docs do not settle instead of
  deciding it.
