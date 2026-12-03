# RelFlow

[RelFlow](https://github.com/relflow/relflow) builds a neural model over typed,
nested records. This adapter derives fields and joins from the supplied
relational database and trains one fixed recipe per training-set size tier.

Two dated versions are registered:

- `relflow-2026-11-04`: the original adapter, described under
  [Model and training](#model-and-training).
- `relflow-2026-11-30`: adds outcome histories, dated related rows and per-tier
  stopping rules, described under [relflow-2026-11-30](#relflow-2026-11-30).

Both run on the pinned `relflow` 0.6.0 SDK.

## Installation

The optional backend requires Python 3.12 and DuckDB 1.5 or newer:

```bash
uv sync --python 3.12 --all-packages --extra relflow
```

For CPU execution, add `--group cpu`. The `relflow` extra cannot be combined
with KurveRSC, which requires NumPy 1; RelFlow requires NumPy 2.

## Running RelFlow

Run one task through the RelArena CLI:

```bash
OMP_NUM_THREADS=1 uv run --all-packages --extra relflow relarena \
    --model relflow-2026-11-30 \
    --datasets rel-f1 --tasks driver-dnf \
    --output relflow_driver_dnf.csv
```

Omit `--datasets` and `--tasks` to run all 21 RelBench v1 entity tasks.
The registered search space contains one configuration per tier, so
`--n-trials` does not add candidate configurations.

## Model and training

This section describes `relflow-2026-11-04`.
The original inner training-anchor count selects the tier and remains fixed
during the train+validation refit. Fields, datatypes and bounded join paths are
derived from keys and validation-censored column measurements. The model consumes
raw values and timestamp ages, with per-anchor censoring of histories and timed
lookups.

| Setting | SMALL | MEDIUM | LARGE |
| --- | ---: | ---: | ---: |
| Inner training anchors | <20,000 | 20,000–499,999 | ≥500,000 |
| Width / root layers / heads | 128 / 2 / 4 | 64 / 2 / 8 | 64 / 2 / 8 |
| Branch layers / heads / summary vectors | 1 / 4 / 4 | 2 / 4 / 1 | 2 / 4 / 1 |
| Model outer / inner history caps | 128 / 32 | 64 / 32 | 32 / 16 |
| Training batch size | 64 | 512 | 512 |
| Loader workers on CUDA | 0 | 0 | 2 |
| Shuffle buffer rows | 16,384 | 16,384 | 2,048 |
| DuckDB memory / spill limits | 16 / 64 GB | 16 / 128 GB | 32 / 256 GB |

The complete settings live in
[`recipes.json`](../../packages/relarena/src/relarena/models/relflow/recipes.json).
All tiers use eight pass-equivalents, AdamW at a constant learning rate,
gradient clipping at 0.25, zero neural dropout and EMA with decay 0.995.
Regression optimizes MAE. Training randomly crops contiguous history windows;
prediction uses deterministic tails. Text fields use frozen
`sentence-transformers/all-MiniLM-L6-v2` weights at revision
`1110a243fdf4706b3f48f1d95db1a4f5529b4d41`.

The final refit intentionally places shuffled training anchors before
validation-period anchors on every source pass. The bounded shuffle buffer
retains this recency bias, so the final EMA weights emphasize validation-period
rows. Those anchors retain histories frozen at the validation boundary;
prediction uses the harness-supplied evaluation database.

## relflow-2026-11-30

This version keeps the tiers and derived structure above and adds to each anchor:

- **Outcome histories.** Each entity's earlier fitting labels, each visible once
  it has matured (anchor time plus the task horizon), with their mean.
- **Point-in-time aggregates.** Counts of each direct dated relation over the
  whole history, the last horizon and the last four horizons, means of its
  numeric columns, and leave-one-out label counts and means of peers that share
  a declared foreign key.
- **Dated related rows.** Related rows and prior outcomes are each indexed on
  their own clock.

Regression labels that are all integral train an ordinal target; others train a
number target. In MEDIUM and LARGE, a nonnegative regression target with at least
5% zeros gets a zero hurdle. SMALL regression instead predicts a distribution over
48 quantile bins of the fitting labels (zeros get their own bin) and reads out its
median.
Text fields read up to 128 tokens.

| Setting | SMALL | MEDIUM | LARGE |
| --- | ---: | ---: | ---: |
| Width / root layers / heads | 112 / 3 / 4 | 128 / 1 / 8 | 128 / 1 / 8 |
| Branch layers / heads / summary vectors | 1 / 4 / 5 | 1 / 4 / 2 | 1 / 4 / 2 |
| Model outer / inner history caps | 128 / 32 | 40 / 8 | 40 / 8 |
| Training batch size | 32 | 512 | 512 |
| Loader workers on CUDA | 0 | 4 | 4 |
| Stop | entropy rule | training holdout | training holdout |
| Wall-clock budget per run | none | 11 h, 30% to the tuning trial | 14 h, 35% to the tuning trial |

The complete settings live in
[`recipes-2026-11-30.json`](../../packages/relarena/src/relarena/models/relflow/recipes-2026-11-30.json).

- **SMALL** snapshots twice per pass for up to 12 passes. For every task,
  prediction finds the first snapshot k whose mean predictive entropy on the
  predicted rows falls to 0.8 of the first snapshot's, then averages snapshots
  1..k (or all of them, if none reaches 0.8). This rule reads no labels. Binary
  tasks average probabilities; regression averages bin distributions and reads
  out the median.
- **MEDIUM and LARGE** withhold about 5% of training anchors, bounded to
  1,000–20,000 rows: the most recent anchors of randomly drawn entities.
  Validation runs every half pass (at most every 2,000 steps), training stops
  after 8 validations without improvement, and the
  model rolls back to the best validated weights. Training stops early when the
  rest of the run would not fit in the budget. On CUDA, the micro-batch is
  probed against the heaviest rows, and an out-of-memory error halves it and
  resumes from the last checkpoint with gradient accumulation.

Runs are seeded but not bit-reproducible: fused attention kernels and TF32 trade
exact reruns for speed and memory, and wall-clock budgets stop at
hardware-dependent steps. The budgets keep each MEDIUM and LARGE run, including
preparation and prediction, within the 24-hour runtime ceiling.

## Runtime and resources

Preparation, text encoding and training run inside `fit`; no separate cache
warmer is required. Default-only benchmark timing includes the final refit and
prediction; the diagnostic inner fit is recorded separately. The runtime ceiling
is 24 hours on the largest tasks, including preparation. See the
[runtime policy](../tuning-regime.md).

GPU execution is recommended for the full suite. DuckDB limits in the table
bound its own memory and spill use; they are not measured peak host or GPU
memory for the complete process. CPU loaders always use zero workers. An
out-of-memory error fails the run without reducing its batch or training budget.
Maintainers reproduce submissions on their benchmark hardware and add
`baseline_results` after the rerun.
