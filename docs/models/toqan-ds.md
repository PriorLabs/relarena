# Toqan-DS

`toqan-ds` flattens a censored relational database into tabular features inside
DuckDB and pairs those features with either LightGBM or NVIDIA's
`Kumo-Tabular-L` tabular foundation model.

Two models share the `toqan_ds` package:

- `toqan-ds-lightgbm`: CPU-only LightGBM over DuckDB DFS v3+ and stationary
  matured outcome-history features (`use_outcome_history=True`,
  `use_text=False`).
- `toqan-ds-kumo`: multi-bag, multi-seed NVIDIA `Kumo-Tabular-L` over DuckDB
  DFS v3+, stationary matured outcome history, and dense text embeddings
  (`use_outcome_history=True`, `use_text=True`).

Both models register a single fixed configuration (`is_tunable=False`), set
`refit_on_full_data=True`, and support `BINARY_CLASSIFICATION` and
`REGRESSION`. `--n-trials` does not add candidate configurations.

## Installation

For CPU-only `toqan-ds-lightgbm`:

```bash
uv sync --all-packages --group cpu --extra toqan-ds
```

For GPU-accelerated `toqan-ds-kumo` (GPU strongly recommended):

```bash
uv sync --all-packages --extra toqan-ds-kumo
```

Both extras pin `toqan-ds==0.1.2`. `toqan-ds-kumo` also pins
`structured-data-models==0.3.0`, which internally pins NVIDIA's
[`nvidia/Kumo-Tabular`](https://huggingface.co/nvidia/Kumo-Tabular)
checkpoints (`large/classifier.pt` and `large/regressor.pt`) at Hugging Face
revision `v1.0.1` (`3c3e10bbdb590ace29e7026847f92db3c603096d`).

Our 21-task RelBench v1 runs used Python `3.11.17`, `duckdb==1.5.0`,
`lightgbm==4.6.0`, `structured-data-models==0.3.0`, `torch==2.13.0`, and
`relbench==2.1.2`.

## Running Toqan-DS

Run one task with `toqan-ds-lightgbm`:

```bash
OMP_NUM_THREADS=1 uv run --all-packages --extra toqan-ds relarena \
    --model toqan-ds-lightgbm \
    --datasets rel-f1 \
    --tasks driver-dnf \
    --output toqan_ds_lightgbm_driver_dnf.csv
```

Run one task with `toqan-ds-kumo`:

```bash
OMP_NUM_THREADS=1 uv run --all-packages --extra toqan-ds-kumo relarena \
    --model toqan-ds-kumo \
    --datasets rel-f1 \
    --tasks driver-dnf \
    --output toqan_ds_kumo_driver_dnf.csv
```

Omit `--datasets` and `--tasks` to run all 21 RelBench v1 entity tasks.

## Feature pipeline

Both models fit their feature plans strictly inductively on `train_table`
inside `fit` and replay those frozen plans point-in-time on `table` inside
`predict`:

- **DuckDB DFS v3+ (`build_dfs_features`, `preset="v3"`).** Derives
  schema-driven 1-hop, 2-hop, and static-graph relational aggregations from
  primary/foreign keys with per-anchor timestamp censoring
  (`filter_target_names=False`, which is now also the package default in
  `toqan-ds==0.1.2`). The feature plan is uniform across all table sizes, with
  no 3-hop joins and no all-neighbour 2-hop event aggregates. Secondary 2-hop
  event tables attach through each entity's latest connected parent record.
  Column selection uses data-driven statistics instead of column names, and each
  parent lookup table shares one budget of 8 columns ranked by information
  across numeric and categorical columns.
- **Stationary matured outcome history (`build_outcome_history_features`,
  `stationary_only=True`).** Aggregates each entity's earlier training labels
  once they have matured (`seed_time + task.timedelta <= anchor_time`) within
  the phase visibility cutoff.
- **Point-in-time text embeddings (`toqan-ds-kumo` only, `use_text=True`).**
  Encodes all eligible prose columns with frozen
  [`BAAI/bge-small-en-v1.5`](https://huggingface.co/BAAI/bge-small-en-v1.5) at
  revision `5c38ec7c405ec4b44b94cc5a9bb96e735b38267a` using chunked embedding
  accumulation so 100% of training and evaluation texts are kept with no
  train/test cap mismatch. Embeddings are compressed with train-fitted SVD
  (16 components). For timed child and parent-of-child text sources, each row
  uses its single latest pre-cutoff text uniformly across every table size. At
  most 16 text sources are kept; no RelBench v1 task has more than 9.
- **Label-free feature cleaning.** DFS first drops all-null, constant, and
  highly correlated numeric columns (`|r| > 0.98`). `filter_label_free_features`
  then drops nested, empty, and constant columns and exact duplicates. Both steps
  use only the rows passed to `fit`, and neither reads target labels.
- **Foundation-model preprocessing (`toqan-ds-kumo` only,
  `RobustFMPreprocessor`).** Fits quantile clipping (0.1% and 99.9%), a signed
  `log1p` for large-valued columns, and categorical codes on `train_table`, and
  transforms only sampled context and query batches on the fly during `predict`
  to bound host memory.

## `toqan-ds-lightgbm`

`toqan-ds-lightgbm` trains LightGBM through RelArena's shared
`relarena.models._shared.gbdt.lgb` helper with fixed hyperparameters
(`learning_rate=0.03`, `num_leaves=63`, `min_data_in_leaf=50`,
`bagging_fraction=0.8`, `bagging_freq=1`, `feature_fraction=0.7`,
`force_col_wise=True`), optimizing binary log-loss (monitored by AUC) for
binary tasks and L1 / MAE (`regression_l1`) for regression tasks.

**Internal 15% chronological training holdout.** Holding out the
chronologically latest 15% of `train_table` inside `fit` selects
`num_boost_round` (up to 2,000 trees with `early_stopping_rounds=100`) without
ever reading `val_table`. The code falls back to a stratified split if either
side has one binary class, and to 500 trees if the holdout would have fewer than
20 rows; neither fallback is used on RelBench v1. LightGBM is then fitted a second
time, on 100% of `train_table`, for the selected number of rounds.

This differs from the advice in
[`docs/adding-a-model.md`](../adding-a-model.md#3e-refit-on-full-data), which
suggests that a model refitted on train + val reuses the iteration count found
while tuning. Here the final refit chooses the count again, from the latest 15% of
train + val, so validation labels influence the number of rounds as well as the
trees. Test labels are never used. `relflow-2026-11-30`
([#91](https://github.com/PriorLabs/relarena/pull/91)) also stops its MEDIUM and
LARGE tiers on a holdout taken from the training table, although it withholds about
5% of anchors by entity and does not refit on them.

## `toqan-ds-kumo`

`toqan-ds-kumo` runs frozen `Kumo-Tabular-L` in context with 4 context bags
(`n_bags=4`), 16 estimators per bag (`num_estimators=16`), up to 100,000
context rows per bag (`context_rows=100_000`), and query batches of 8,192 rows
(`query_batch_rows=8192`). When `train_table` exceeds 100,000 rows and
timestamps are present, tie-safe recency bagging draws bags with recency
fractions `(0.0, 0.50, 0.25, 0.75)`. On RelBench v1, this applies to 10 tasks
in both phases (all four `rel-amazon` tasks, both `rel-hm` tasks, all three
`rel-stack` tasks, and `rel-trial/site-success`) and to `rel-avito/user-visits`
in the final refit only (`86,619` rows in tuning, `116,598` in refit).

**Deterministic regression head selection (`hurdle.py`).** Profiling training
labels alone selects one head with no internal holdout or blending:

- Non-negative targets (`min(y) >= 0`) always use `log1p` space and clip
  predictions at `0.0`:
  - `hurdle_log1p` when at least 5% of labels are zero and at least 50 labels
    are positive. The hurdle combines `p(x) = P(Y > 0 | X = x)` with
    conditional positive quantiles `Q_+(q | x)` to compute the exact L1 / MAE
    Bayes-optimal unconditional median (`0` when `p(x) <= 0.5`, else
    `Q_+((p(x) - 0.5) / p(x) | x)`). `log1p` quantiles invert monotonically via
    `expm1`.
  - `direct_log1p` for all other non-negative targets.
- Targets containing negative values use `direct_raw` with no lower clip.

Across the 9 RelBench v1 regression tasks, the selected head is identical in
both phases:

| Head | Tasks |
| --- | --- |
| `hurdle_log1p` (6 tasks) | `rel-amazon/user-ltv`, `rel-event/user-attendance`, `rel-hm/item-sales`, `rel-stack/post-votes`, `rel-trial/site-success`, `rel-trial/study-adverse` |
| `direct_log1p` (3 tasks) | `rel-amazon/item-ltv`, `rel-avito/ad-ctr`, `rel-f1/driver-position` |
| `direct_raw` (0 tasks) | Used only when training labels contain negative values |

**Mixed precision (AMP) on CUDA.** Binary classification runs in `bf16`
because its wider exponent range avoids overflow. Regression runs in `fp16`
because its finer mantissa (10 bits vs. 7 bits in `bf16`) better separates the
999 closely spaced conditional quantiles.

## Hardware, runtime, and `time_limit`

Feature synthesis, text encoding, and model fitting run inside `fit` and
`predict`; no separate cache warmer is required.

- **CPU and host RAM (`toqan-ds-lightgbm` and `toqan-ds-kumo`).** Default
  execution uses 8 CPU threads (`threads=8`). DuckDB's own memory limit defaults
  to `32GiB` and it spills to disk when needed, while the full Python process
  needs more memory on the largest schemas. Measured with `/usr/bin/time -v`
  maximum resident set size across all 21 RelBench v1 tasks on `v0.1.2`:
  - `toqan-ds-lightgbm`: peak `52.9 GiB` (`rel-stack/user-badge`), median
    `29.9 GiB`.
  - `toqan-ds-kumo`: peak `103.7 GiB` (`rel-stack/user-badge`), median
    `52.2 GiB`.
- **GPU VRAM (`toqan-ds-kumo`).** A CUDA GPU is strongly recommended. Our
  21-task runs used one NVIDIA H200 per task, with `nvidia-smi` peak memory
  sampled every 3 seconds reaching `44.9 GiB` (`rel-stack/post-votes`;
  `rel-stack/user-engagement` `44.8 GiB`, `rel-stack/user-badge` `44.7 GiB`).
  No lower VRAM minimum has been measured. Hurdle heads load the classification
  and regression checkpoints sequentially and release CUDA memory between stages
  to bound peak VRAM.
- **`time_limit` is accepted but not enforced.** Most of the time goes into
  building features with DuckDB and, for `toqan-ds-kumo`, into text embedding and
  prediction. A partly built feature table cannot be used, so stopping there would
  give no model. Two parts are iterative and could be cut short, but are not:
  `toqan-ds-kumo` loops over 4 context bags (twice for hurdle heads), and
  `toqan-ds-lightgbm` fits twice, with up to 2,000 rounds in the first fit. Work is
  bounded by these fixed settings instead of by a clock. Measured across all 21
  RelBench v1 tasks on `v0.1.2` (against RelArena's 24-hour per-task ceiling):
  - `toqan-ds-lightgbm`: max single-task wall time `61.1 min` (`1.02 h` on
    `rel-stack/post-votes`; `60.8 min` fit + predict), median `14.3 min`, sum
    `6.77 h` (`6.64 h` fit + predict) across all 21 tasks.
  - `toqan-ds-kumo`: max single-task wall time `169.3 min` (`2.82 h` on
    `rel-amazon/user-ltv`; `168.1 min` fit + predict), median `19.2 min`, sum
    `16.31 h` (`16.16 h` fit + predict) across all 21 tasks.
