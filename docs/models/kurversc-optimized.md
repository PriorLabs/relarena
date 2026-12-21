# KurveRSC 0.3.0

`kurversc-2026-12-21` is a CPU system for binary classification and regression.
Use the dated identifier to run this submission. The [September](kurversc.md)
and [October](kurversc-staged.md) registrations remain available by date.

## Run from a source checkout

The RelArena process uses the existing `kurversc` extra to export the two
censored splits in the version-2 Parquet format. Only the forecast worker
fits models. Install it separately to preserve the historical registrations
and allow the worker to use pandas 3 while RelArena uses pandas 2.

Run these commands from the repository root with Python 3.12 and uv. The
[worker requirements](kurversc-optimized-requirements.txt) pin the public
[KurveRSC commit](https://github.com/kurveai/kurversc/tree/fb65cb7abb2ba7e01939827194f2c8db5f8e8851)
and GraphReduce 1.10.25. Both installations happen before the benchmark.

```bash
uv sync --locked --all-packages --group cpu --extra kurversc --python 3.12
uv venv --python 3.12 .venv/kurversc-worker
uv pip install --python .venv/kurversc-worker/bin/python \
  -r docs/models/kurversc-optimized-requirements.txt
export KURVERSC_OPTIMIZED="$PWD/.venv/kurversc-worker/bin/kurversc-optimized"

OMP_NUM_THREADS=1 uv run --no-sync relarena \
  --model kurversc-2026-12-21 --seed 0 --datasets rel-f1 \
  --tasks driver-position driver-dnf --output kurversc-f1.csv
```

For all 21 tasks, omit the dataset and task filters and choose a new output
file. Set `TMPDIR` to local scratch with room for both snapshots, feature
blocks and DuckDB spill. The worker uses four threads and a 12 GiB DuckDB
memory limit. The harness, feature arrays and learner allocate additional
memory. The adapter uses the smaller of the supplied time budget and 23 hours
per task. It charges export time against that budget, cleans up temporary
data on exit and propagates worker failures.

## How the system works

1. The [adapter](../../packages/relarena/src/relarena/models/kurversc/optimized.py)
   uses the caller's inner and outer snapshots. It declares strict event
   cutoffs on shallow table copies. Events must be available at their event
   time. The optimized graph expects scalar integer keys and unique
   entity–timestamp requests. The outer request table must be target-free.
2. GraphReduce computes time-aware aggregates for a set of forecast requests
   together. Candidate feature groups and training windows share those
   aggregates within a split. Batching large reductions and using memory-mapped
   float32 blocks limit the number of resident copies.
3. KurveRSC screens candidate fits on up to 10,000 training examples and
   12,000 validation requests. The main search compares up to three leading
   candidates alongside recent and pooled controls on larger samples. Repeated
   fits with identical inputs can share predictions. The system can generate
   historical forecasts from mature labels to test further changes across
   earlier periods and seeds. This work happens inside the timed worker.
4. The worker refits the selected procedure on eligible training and validation
   examples. The adapter checks the returned keys and restores the original
   request order. RelArena computes all test metrics. The same settings apply
   to every task, with CatBoost as the downstream learner and a
   validation-gated sparse text option.

## Local comparison before maintainer reproduction

The figure adds the [21 author-measured scores](https://github.com/kurveai/kurversc/blob/fb65cb7abb2ba7e01939827194f2c8db5f8e8851/docs/kurversc-0.3.0/benchmark.csv)
as one dated system to the [published results at 80788a2](https://github.com/PriorLabs/relarena/blob/80788a220d846011a4e5e7f8e873673f4aea2b91/baseline_results/results.csv).
It uses `relarena.evaluation.compute_leaderboard` on the combined rows with
the default constant-global anchor. It retains all 20 published entries,
including both older KurveRSC versions. The leading intervals overlap.
Maintainers will determine the official scores and runtime on benchmark hardware.

![Local combined Elo estimates for all 21 entries with 95% bootstrap intervals](kurversc-optimized-elo.png)

The [resource figure](https://github.com/kurveai/kurversc/blob/fb65cb7abb2ba7e01939827194f2c8db5f8e8851/output/figures/kurversc-task-resources.png)
compares the [October registration's reproduction](kurversc-staged-resources.md)
with the four-thread December run. The December measurements cover the
forecast worker, excluding input export and external scoring. RelArena times
the complete system call, including export. Hardware and memory accounting
differ between the two measurements.
