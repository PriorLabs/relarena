# Kronecker-2B (OuterProduct)

## Method

Kronecker-2B fine-tunes [Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B)
(`15852e8c`) with rank-32 LoRA adapters on every language-model linear layer.

### Relational prompts

Each prompt includes the task question, the entity, related records, and
the task's labels for the preceding 20 windows. The serializer computes
these labels with the task's `make_table` function. It uses dated rows
strictly before the prediction time and all rows from undated tables.

Within each censored split, the serializer groups columns whose values map
one-to-one in both directions. Missing values must occur in the same rows.
Each column must have at least two distinct nonmissing values and at least
one repeated nonmissing value. The prompt keeps one representative per
group, preferring text and then longer text on average.

The serializer omits keys, URLs, GUIDs and hexadecimal digests from both
dated and undated tables. It computes no counts for omitted values. Numeric
summaries include the mean, minimum, and maximum. If more than half the
observed values are zero, the prompt omits zeros and reports the nonzero mean.

### Training

| Training + validation rows | Batch | Classification learning rate | Max seeds | Max validation scan (epochs) |
|---|---:|---:|---:|---:|
| <10,000 | 32 | 2e-5 | 8 | 6 |
| 10,000–49,999 | 32 | 2e-5 | 8 | 2 |
| 50,000–499,999 | 64 | 3e-5 | 1 | 2 |
| ≥500,000 | 128 | 4e-5 | 1 | None |

AdamW uses 0.01 weight decay, 5% linear warmup, and linear decay.
Classification minimizes cross-entropy on the Yes and No option letters.

For regression, a layer normalization and linear projection predict a
distribution over knots fitted to the training targets. The grid combines
129 equally spaced points with all distinct targets when there are at most
256. Otherwise it combines those 129 points with 256 quantiles of all
targets and 128 quantiles of distinct targets. Duplicate knots are removed.

Each target distributes its weight linearly between adjacent knots.
Training minimizes cumulative ordinal binary cross-entropy weighted by
interval width and normalized by marginal entropy. Peak learning rates
are 6e-5 for LoRA and 3e-4 for the head. The regression token budget can
reduce the seed count or shorten the validation scan.

### Validation and prediction

Each seed evaluates up to 8,192 validation rows at roughly eight checkpoints.
Classification uses negative log-likelihood. Regression uses the lower
mean absolute error of the predicted mean and discrete median at each check.

For each seed, start at its minimum validation loss and advance through
consecutive checkpoints while the increase stays within one standard
error of the minimum. The standard error uses paired loss differences
clustered by entity. Average the resulting update counts across seeds,
convert to epochs, and refit on training and validation rows together.

Classification averages seed log-odds before applying the sigmoid.
Regression averages seed probabilities and uses the mean or discrete
median with lower validation error at the checkpoint nearest the average
stopping point. Predictions are clipped to the training target range.

At 500,000 rows or more, training uses one pass over a seeded sample sized
by token count. Prompts cap entity values at 500 characters and related
values at 120. Regression uses the discrete median.

## Running Kronecker

The registered system is `kronecker-2b`. Run from the workspace root on
Linux with a CUDA GPU supporting BF16. The serializer builds the tables
and row indexes once per split. Up to 16 local processes share read-only
memory mappings of those files. `RELARENA_CPUS` sets the worker limit for
serialization and tokenization.

```sh
uv run --locked --package relarena --extra kronecker relarena --model kronecker-2b --datasets rel-hm --tasks user-churn --output results.csv
```

The scan and sample sizes use a 22-hour estimate including 45 minutes for
preparation. For regression scans the estimate uses the masked test row count.
For sampled training it reserves scoring time from the masked test token count.
The loop runs the scheduled updates and all selected seeds to completion.
It does not stop at `time_limit` because a partial scan changes the selected
duration and a partial refit leaves the ensemble incomplete.

The two H&M runs used one RTX PRO 6000 (96 GB), 16 vCPUs and 96 GiB of RAM.
End-to-end times were 20.96 hours for churn and 17.70 hours for sales.
Across interrupted attempts, Amazon item-LTV and user-LTV took 24.91 and
27.33 hours respectively.

## Historical checkpoints

The comparison script runs one explicitly selected checkpoint through
`run_system_experiment`. Both backbones use model code from the pinned
Hugging Face revisions. The script runs seeds sequentially on one GPU.

- [PIT-4B-201412](https://huggingface.co/Diamegs/PIT-4B-201412/tree/b5403d6fa0dd5cbc3d0619dbf49605935fd28437)
  has a December 2014 cutoff. Prompts over 2,048 tokens lose the oldest
  listed rows first, followed by text shortening and middle truncation.
  `pit` compiles the adapter projections and MLPs. `pit-eager` uses eager
  projections.
- [Relic-Y2K-20B-Chat](https://huggingface.co/GeneralReasoning/Relic-Y2K-20B-Chat/tree/1a4170aab71bb16ebc1455c1d95ab3f3d8293e44)
  has a December 1999 cutoff. It packs independent sequences, uses the
  checkpoint's local and global attention pattern, and runs the full
  regression scan. Each F1 task uses eight seeds.

```sh
uv run --locked --package relarena --extra kronecker python workflows/run_kronecker_cutoff.py pit rel-hm user-churn
uv run --locked --package relarena --extra kronecker python workflows/run_kronecker_cutoff.py pit-eager rel-avito user-clicks
uv run --locked --package relarena --extra kronecker python workflows/run_kronecker_cutoff.py relic rel-f1 driver-dnf
```

The comparison used H200 GPUs. The F1 seeds ran on up to four GPUs in
parallel. The tables use Relic for F1, eager PIT for Avito user-clicks
and compiled PIT for the other 14 tasks. The three rel-event tasks were
not evaluated with a historical checkpoint.

## Results

### Projected RelArena leaderboard for Kronecker-2B (21 tasks)

| Tasks | Rank by normalized loss | Elo | Normalized loss |
|---|---:|---:|---:|
| Overall | 1 of 21 | 2119.7 | 0.04266 |
| Classification | 1 of 21 | 2446.0 | 0.04510 |
| Regression | 1 of 21 | 2223.8 | 0.03942 |

With the same 20 baselines restricted to the 18 common tasks, the historical
checkpoints together rank 5th by Elo (1943.5), 2nd on regression and 10th on
classification. Kronecker-2B evaluated separately ranks 1st overall (2126.4).
These projections use the results at `d01f3e6`.

The Kronecker-2B score for Amazon item-churn uses 1,305,344 training rows
and 10,198 updates.

### Classification

| Task | Qwen AUROC ↑ | Historical |
|---|---:|---:|
| rel-amazon/item-churn | 0.82872 | 0.83058 |
| rel-amazon/user-churn | 0.71260 | 0.71077 |
| rel-avito/user-clicks | 0.64582 | 0.67142 |
| rel-avito/user-visits | 0.67314 | 0.67209 |
| rel-event/user-ignore | 0.87329 | — |
| rel-event/user-repeat | 0.80187 | — |
| rel-f1/driver-dnf | 0.71248 | 0.65660 |
| rel-f1/driver-top3 | 0.83485 | 0.75323 |
| rel-hm/user-churn | 0.70806 | 0.70468 |
| rel-stack/user-badge | 0.89363 | 0.89146 |
| rel-stack/user-engagement | 0.90876 | 0.90778 |
| rel-trial/study-outcome | 0.78210 | 0.67725 |

### Regression

| Task | Qwen MAE ↓ | Historical |
|---|---:|---:|
| rel-amazon/item-ltv | 37.75406 | 39.33594 |
| rel-amazon/user-ltv | 13.64107 | 13.70566 |
| rel-avito/ad-ctr | 0.03148 | 0.03249 |
| rel-event/user-attendance | 0.23353 | — |
| rel-f1/driver-position | 3.75505 | 3.75607 |
| rel-hm/item-sales | 0.03436 | 0.03736 |
| rel-stack/post-votes | 0.06219 | 0.06191 |
| rel-trial/site-success | 0.32301 | 0.36525 |
| rel-trial/study-adverse | 25.88958 | 26.02276 |
