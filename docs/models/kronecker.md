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

The two Qwen H&M runs used one RTX PRO 6000 (96 GB), 16 vCPUs and 96 GiB of RAM.
End-to-end times were 20.96 hours for churn and 17.70 hours for sales.
For Qwen on Amazon, elapsed time from the first start through the final
retry was 24.91 hours for item-LTV and 27.33 hours for user-LTV.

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
  regression scan. Each rel-f1 and rel-event task uses eight seeds.

```sh
uv run --locked --package relarena --extra kronecker python workflows/run_kronecker_cutoff.py pit rel-hm user-churn
uv run --locked --package relarena --extra kronecker python workflows/run_kronecker_cutoff.py pit-eager rel-avito user-clicks
uv run --locked --package relarena --extra kronecker python workflows/run_kronecker_cutoff.py relic rel-f1 driver-dnf
uv run --locked --package relarena --extra kronecker python workflows/run_kronecker_cutoff.py relic rel-event user-ignore
```

The historical comparison uses one backbone per task. Each checkpoint's
published cutoff precedes the first test timestamp in its group.

| Datasets | Tasks | Backbone | Earliest test date |
|---|---:|---|---|
| rel-f1 | 3 | Relic | 2010-03-02 |
| rel-event | 3 | Relic | 2012-11-29 |
| rel-amazon, rel-avito, rel-hm, rel-stack, rel-trial | 15 | PIT | 2015-05-14 |

Use `pit-eager` for rel-avito/user-clicks and `pit` for the other 14 PIT
tasks. The comparison ran on H200s, with up to four seeds in parallel per
rel-f1 task and eight per rel-event task. These runs do not establish
a 24-hour single-GPU runtime.

## Results

### Projected RelArena leaderboard (21 tasks)

Each projection adds one result per task to the same 20 baselines at
`d01f3e6`. The two variants are ranked separately. PIT + Relic uses the
checkpoint assignments above. The Qwen H&M scores omit postal codes.

| Variant | Tasks | Elo | Elo rank | Normalized loss | Loss rank |
|---|---|---:|---:|---:|---:|
| Kronecker-2B (Qwen) | Overall | 2119.7 | 1 | 0.04266 | 1 |
| PIT + Relic | Overall | 1960.6 | 3 | 0.09342 | 2 |
| Kronecker-2B (Qwen) | Classification | 2446.0 | 1 | 0.04510 | 1 |
| PIT + Relic | Classification | 2269.9 | 8 | 0.09966 | 9 |
| Kronecker-2B (Qwen) | Regression | 2223.8 | 1 | 0.03942 | 1 |
| PIT + Relic | Regression | 2082.4 | 1 | 0.08509 | 1 |

The Qwen score for Amazon item-churn comes from an earlier run with
1,305,344 training rows and 10,198 updates. It has not been rerun with
the current sampling rule.

### Classification

| Task | Qwen AUROC ↑ | PIT + Relic AUROC ↑ |
|---|---:|---:|
| rel-amazon/item-churn | 0.82872 | 0.83058 |
| rel-amazon/user-churn | 0.71260 | 0.71077 |
| rel-avito/user-clicks | 0.64582 | 0.67142 |
| rel-avito/user-visits | 0.67314 | 0.67209 |
| rel-event/user-ignore | 0.87329 | 0.90140 |
| rel-event/user-repeat | 0.80187 | 0.80194 |
| rel-f1/driver-dnf | 0.71248 | 0.65660 |
| rel-f1/driver-top3 | 0.83485 | 0.75323 |
| rel-hm/user-churn | 0.70806 | 0.70468 |
| rel-stack/user-badge | 0.89363 | 0.89146 |
| rel-stack/user-engagement | 0.90876 | 0.90778 |
| rel-trial/study-outcome | 0.78210 | 0.67725 |

### Regression

| Task | Qwen MAE ↓ | PIT + Relic MAE ↓ |
|---|---:|---:|
| rel-amazon/item-ltv | 37.75406 | 39.33594 |
| rel-amazon/user-ltv | 13.64107 | 13.70566 |
| rel-avito/ad-ctr | 0.03148 | 0.03249 |
| rel-event/user-attendance | 0.23353 | 0.23378 |
| rel-f1/driver-position | 3.75505 | 3.75607 |
| rel-hm/item-sales | 0.03436 | 0.03736 |
| rel-stack/post-votes | 0.06219 | 0.06191 |
| rel-trial/site-success | 0.32301 | 0.36525 |
| rel-trial/study-adverse | 25.88958 | 26.02276 |
