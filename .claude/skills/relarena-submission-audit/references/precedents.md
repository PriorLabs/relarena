# Precedents from earlier submission audits

One entry per ruling, with the comment it comes from. Newer docs override an older ruling.

## Triggers and generality

- The narrower the set of tasks a rule fires on, and the more arbitrary its action, the
  better it needs to be justified. KurveRSC
  ([#80](https://github.com/PriorLabs/relarena/pull/80#issuecomment-6466025346)).
- A check that runs for one task type only (MAE) must apply to all task types with
  comparable sensitivity, or be dropped
  ([#80](https://github.com/PriorLabs/relarena/pull/80#issuecomment-6628213903)).
- A setting picked by task name is not allowed: a batch size set for three named tasks became
  one batch size per tier
  ([#82](https://github.com/PriorLabs/relarena/pull/82#issuecomment-6659529763)).
- Drop task identifiers from the adapter even when their only reader is switched off for
  the submission, if it is on by default in the package
  ([#94](https://github.com/PriorLabs/relarena/pull/94#issuecomment-7479625186)).

## Tiers and thresholds

- Size tiers at 20k and 500k training anchors are fine
  ([#82](https://github.com/PriorLabs/relarena/pull/82#issuecomment-6659529763)).
- Cut-offs at 10k and 20k, giving two presets of 4 tasks each, are not
  ([#87](https://github.com/PriorLabs/relarena/pull/87#issuecomment-7200531384),
  [#87](https://github.com/PriorLabs/relarena/pull/87#issuecomment-7225591548)).
- A different stopping rule per tier makes a different model per tier
  ([#91](https://github.com/PriorLabs/relarena/pull/91#issuecomment-7288399189)).
- A threshold fitted on a few tasks (an entropy stop at 0.84 on 5 tasks): one rule for the
  whole tier, a coarse value, and a sensitivity sweep from 0.5 to 0.9
  ([#91](https://github.com/PriorLabs/relarena/pull/91#issuecomment-7288891085),
  [#91](https://github.com/PriorLabs/relarena/pull/91#issuecomment-7320906200)).
- RelGT is not a reference for submissions: it is a maintainer-run baseline with up to 41h
  of GPU time ([#87](https://github.com/PriorLabs/relarena/pull/87#issuecomment-7225591548)).

## Runtime

- The whole run counts, including the inner phase and preprocessing
  (`docs/adding-a-model.md`, "Shared end-to-end runtime constraint"). An earlier answer that
  the inner fit does not count
  ([#82](https://github.com/PriorLabs/relarena/pull/82#issuecomment-6659529763)) is
  superseded; the same thread already noted that preprocessing counts
  ([#82](https://github.com/PriorLabs/relarena/pull/82#issuecomment-6750551484)).
- Preparation inside `fit` is fine and is timed with it. A separate cache warmer must be
  public and label-free, and its time counts
  ([#82](https://github.com/PriorLabs/relarena/pull/82#issuecomment-6659529763)).
- Stay under 12h per task where possible; up to 24h is the exception on the largest tasks.
  Ask which tasks the author expects above 12h
  ([#87](https://github.com/PriorLabs/relarena/pull/87#issuecomment-7225591548)).

## Packaging

- Install from PyPI with exact pins, not from git commits or branches
  ([#80](https://github.com/PriorLabs/relarena/pull/80#issuecomment-6628213903),
  [#94](https://github.com/PriorLabs/relarena/pull/94#issuecomment-7479625186)).
- A pin that moves a shared dependency (duckdb) for every other model needs a reason
  ([#82](https://github.com/PriorLabs/relarena/pull/82#issuecomment-6659529763)).
- Code credited to a non-public upstream is the author's own code: move it out of
  `_vendor/` and drop the vendoring entries
  ([#82](https://github.com/PriorLabs/relarena/pull/82#issuecomment-6659529763)).
- Remove code without a caller
  ([#80](https://github.com/PriorLabs/relarena/pull/80#issuecomment-6628213903)).
- Model docs say how the method works, how to run it and what hardware it needs
  ([#82](https://github.com/PriorLabs/relarena/pull/82#issuecomment-6659529763),
  [#94](https://github.com/PriorLabs/relarena/pull/94#issuecomment-7479625186)).
- Moving model logic into the author's package is encouraged, not required
  ([#87](https://github.com/PriorLabs/relarena/pull/87#issuecomment-7225591548),
  [#91](https://github.com/PriorLabs/relarena/pull/91#issuecomment-7320906200),
  [#94](https://github.com/PriorLabs/relarena/pull/94#issuecomment-7479625186)).
