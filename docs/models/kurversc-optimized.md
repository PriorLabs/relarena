# KurveRSC 0.3.1 shared search

Use `--model kurversc-latest` to run KurveRSC 0.3.1. RelArena records
`kurversc-2026-12-26` in the results. Use that dated name to reproduce this
version after the alias moves. This CPU system supports binary classification
and regression at seed 0. The [September](kurversc.md) and
[October](kurversc-staged.md) registrations use the separate
`kurversc-staged` extra.

Older leaderboards used `kurversc-latest` for the [October staged
system](kurversc-staged.md#reproduction-and-provenance). Its scores remain
under `kurversc-2026-10-22` in the results CSV.

KurveRSC 0.3.1 ships the complete forecasting procedure. For standalone
use, install `kurversc==0.3.1` and follow the [dataframe example](https://github.com/kurveai/kurversc/blob/v0.3.1/examples/inductive_forecast.py).
The RelArena extra below fixes the benchmark environment.

## Reproduce a run

From the RelArena checkout, use the locked `kurversc` extra. It installs
`kurversc[staged]==0.3.1` and `graphreduce==1.10.25`. The staged dependency
pins include pandas 2.3.3, CatBoost 1.2.10 and DuckDB 1.2.2.

```bash
uv sync --locked --all-packages --no-dev --group cpu --extra kurversc --python 3.12
export OMP_NUM_THREADS=1
export KURVERSC_SCRATCH_DIR="$(mktemp -d /tmp/kurversc.XXXXXXXX)"
export KURVERSC_AUDIT_DIR="$PWD/kurversc-audit"
mkdir -p "$KURVERSC_AUDIT_DIR"

uv run --no-sync relarena --model kurversc-2026-12-26 --seed 0 \
  --datasets rel-f1 --tasks driver-position --output kurversc-f1.csv
```

For all 21 tasks, omit both filters and use a fresh output file.

```bash
uv run --no-sync relarena --model kurversc-2026-12-26 --seed 0 --output kurversc-all.csv
```

Choose a writable **local** scratch filesystem. KurveRSC creates a
temporary directory under `KURVERSC_SCRATCH_DIR` or the default Python
temporary directory, passes that directory to the worker as `TMPDIR` and
cleans it after the process exits. Budget for both database snapshots,
mapped features and temporary spill. The worker uses four DuckDB and
training threads with a 20 GiB DuckDB budget. Some CatBoost prediction calls
use the library's default CPU parallelism. The harness and learners use
additional memory. The smaller of 23 hours and the supplied time limit
covers export, search, refit and cleanup.

For capacity planning, an earlier local run with the same snapshot format
sampled 43.11 GiB of scratch for H&M item-sales and 35.17 GiB for user-churn.
Allow at least 64 GiB free per concurrent worker, preferably more. A single
DuckDB connection can spill up to 64 GiB in addition to the exported files.
Use node-local space on hosts with NFS home directories. Sampling may miss
short peaks. This setting affects storage only. A 12 GiB DuckDB limit was insufficient
for a peer join during a previous run. The current budget applies to all
tasks and phases. Run one task at a time on a host with at least 48 GiB RAM.

The optional `KURVERSC_AUDIT_DIR` must exist. Each successful call saves
`selection.json`, `portable-results.json` and `predictions.parquet` in a
unique subdirectory. Keep prediction files private. Use separate destination
directories per task when collecting evidence for review. The worker records
the selection gates and training support in the first two files.

## Swapping the learner

Choose **one learner per run**. The registered system fixes the CatBoost
adapter. For a local comparison, pass another built-in name or a trusted
installed factory to the Python API. This creates a separate unregistered
system with a distinct name. The factory runs once in the timed worker.
The worker removes inherited `PYTHONPATH` and search overrides.

```python
from relarena.models.kurversc import system_with_learner
from relarena.runner import run_system_experiment

system = system_with_learner("sklearn")
run = run_system_experiment(system, "rel-f1", "driver-position", seed=0, download=False)
```

For custom code, install a module that exports a function such as
`my_package.adapters:make`. The function takes the keyword `threads` and
returns a named adapter. Pass this factory path to `system_with_learner`.
The lower-level `kurversc.inductive.run(..., model_backend=adapter)` also accepts
an instance, and the module CLI accepts `--model-backend my_package.adapters:make`.

Implement `name` and `fit(x, y, *, kind, categorical, seed)`. Each call
trains fresh state on the supplied feature frame and mature labels.
Return a callable taking a feature frame and producing one finite value
per row in input order. For classification return the probability of
class 1. Predictions must be independent of the other requests. Keep
fit-specific state inside the callable. Expose reproducible, JSON-safe
hyperparameters via `settings()`. Custom code is trusted Python code.

- The same adapter supplies the reference, ranking if offered, screening,
  text, distribution fits and final predictions. Each view or window can
  train a fresh model. Validation can assign weights across those fits.
  Changing the learner repeats the entire selection.
- The default capabilities are binary classification and regression.
  Restrict these via `objectives` if necessary. Unsupported primary tasks
  fail before search. The worker skips incompatible optional fits. Native
  multiclass, ordered and quantile losses require `fit_objective`. Binary
  thresholds can supply distributions using only the selected learner.
  Without native ranking, the worker uses training statistics.
- For smaller training contexts set `bounded_context = True`. The maximum
  is 4,000 rows per fit or a smaller `max_train_rows` (minimum six).
  The package's own narrower limit also applies. The three-age reference
  first divides this budget by three. Extended history is disabled.
- `selection.json` records the requested backend, implementation, available
  source hashes, version, settings and capabilities under `learner_binding`.
  The worker checks that the binding stays fixed. `portable-results.json`
  records individual training calls in `timings.inner_fits` and
  `timings.outer_fits`. A missing backend or failed fit raises an error.

## Forecast procedure

The [adapter](../../packages/relarena/src/relarena/models/kurversc/optimized.py)
passes the supplied censored splits to [KurveRSC](https://github.com/kurveai/kurversc/blob/v0.3.1/kurversc/forecast.py).
The package exports both snapshots and runs the forecast. The inner snapshot
determines the schema and routing plan. Training profiles prioritize varying,
well-covered fields and use their values to resolve ties. Parallel keys and
source attributes get the same aliases at refit. These planning decisions
are phase-wide. Event joins require availability strictly before each
observation time. A training label requires availability by that time.
Compacted numeric graph blocks use float32 in memory and on disk. In those
blocks, magnitudes below `1e-12` are treated as zero. Parallel reductions
can otherwise turn cancellation noise into tree splits. This absolute
tolerance can also remove useful measurements in very small units.
Trajectory, wait and tempo features use separate float32 conversions.

The [worker](https://github.com/kurveai/kurversc/blob/v0.3.1/kurversc/inductive.py)
runs under the current interpreter. Each task follows the same procedure.

1. **Reference.** The [direct forecaster](https://github.com/kurveai/kurversc/blob/v0.3.1/kurversc/vintage.py)
   draws up to 16,384 mature examples. It constructs observation times
   at the original forecast time, half a split interval earlier and one
   split interval earlier. The interval comes from the protocol cutoffs.
   Two fits use all three observations. Two use only the original time.
   The default adapter uses depths five and seven. Both pairs include a
   fit with historical targets normalized within their release dates.
   Each model sees only training outcomes. At inference each request uses
   its own timestamp and the snapshot boundary. The worker averages
   forecasts within each pair. At delay `d` target horizons, the pair
   trained across all three ages, the fresh pair and the pooled direct fit
   have relative weights `sqrt(1+d)`, one and two, normalized jointly.
   At zero delay this gives equal weight to the four-model mean and the
   larger pooled fit. Longer gaps reduce each fresh-only forecast's
   influence once. The square root is a heuristic motivated by error
   growth under independent increments. The delay is specific to each
   forecast. Only one of these databases has naturally late requests.
   The evidence for transfer to other databases remains limited.
2. **Search.** The [portfolio](https://github.com/kurveai/kurversc/blob/v0.3.1/kurversc/portfolio.py)
   screens graph features and temporal windows with at most 10,000
   training rows and 12,000 calibration queries. A pooled control and a
   recent control join the three leading candidates. Ordinary fits use up
   to 250,000 training examples. Narrower views cap width at 128 fields.
   When the ordinary cap would truncate the ledger, the numeric projection
   can use up to five times the row budget for pooled and five-period fits.
   Both losses can use event timing, historical parent text and a summary
   of the variation between linked entities. On up to 100,000 mature rows,
   the text view fits a TF-IDF vocabulary (up to 16,384 unigrams and
   bigrams) and up to 128 SVD dimensions. The chosen learner receives
   these numeric features. Only training documents fit the vocabulary and
   projection. For the linked-entity summary, a budget of
   64 measures is shared across routes. The worker computes sums, minima,
   maxima and standard deviations over distinct eligible neighbors.
   One terminal also supplies numeric attributes, category indicators and
   lexical features when supported. To limit cost the worker chooses the
   terminal with the most eligible fields, preferring shorter paths and
   more linked histories on ties. Exact ties follow frozen traversal order.
   It profiles up to 12,000 records visible before the earliest materialized
   training origin. Static records must be linked at that origin.
   A frozen vocabulary with up to 8,192 terms and 12 SVD dimensions
   transforms records in blocks. Each request gets means, sums, maxima
   and sample standard deviations over distinct visible records. The same
   neighborhood view supports a standard fit and the regression histogram.
   When the adapter accepts tree options, extended history averages
   regularized and ordinary fits of that adapter on identical training
   rows. Other adapters use their ordinary fit.
3. **Absolute error.** Regression candidates estimate conditional medians
   using ordered thresholds or empirical cells with ties at the quartiles
   separated from the intervening ranges. The latter fits a classifier for
   cell membership and inverts the empirical training distribution within
   the median cell. This works with arbitrary target scales and signs.
   Nonnegative outcomes support a rate forecast if an exposure is available.
   When the training window has a finite positive exposure, the worker
   clips finite positive exposures to that window's observed range before
   taking logs. With no such observation it skips clipping. Missing,
   nonfinite and nonpositive exposures use the frozen median, which can lie
   outside a particular window. At least 20 zero and 20 positive target
   observations permit a two-part model.
4. **Nomination and confirmation.** A seeded third of validation entities
   determines the proposal. Greedy ensemble selection adds a vote from
   any available family while the calibration score improves, up to four
   votes. The remaining entities provide confirmation. The nominee must
   have a positive lower 95% paired bootstrap bound on confirmation and
   again on full validation. Both checks use the same frozen weights and
   1,000 whole-entity resamples. The gain is AUROC increase or MAE reduction.
   An inconclusive result retains the reference.
5. **Refit.** The selected recipe uses eligible training and validation
   outcomes. Refit projects the frozen routes and event summaries onto the
   selected fields. Any rate features used by the timing model keep their
   original scale, even when other rate models receive no votes. KurveRSC checks keys, restores request order and rejects
   non-finite predictions. RelArena alone scores the test outcomes.

The worker bypasses the package's historical submission policy. It never
adjusts a prediction using other requests. It does not invoke replay,
ordered-event ratings, unit-interval regression or class-balanced sampling.
