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

The serializer omits keys and URLs. It omits GUIDs and hashes in dated
tables and reports only their frequencies in undated tables. Numeric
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

## Results

### Projected RelArena leaderboard

| Tasks | Rank by normalized loss | Elo | Normalized loss |
|---|---:|---:|---:|
| Overall | 1 of 21 | 2119.8 | 0.04338 |
| Classification | 1 of 21 | 2451.7 | 0.04470 |
| Regression | 1 of 21 | 2207.5 | 0.04162 |

### Classification

| Task | AUROC ↑ |
|---|---:|
| rel-amazon/item-churn | 0.82872 |
| rel-amazon/user-churn | 0.71260 |
| rel-avito/user-clicks | 0.64582 |
| rel-avito/user-visits | 0.67314 |
| rel-event/user-ignore | 0.87329 |
| rel-event/user-repeat | 0.80187 |
| rel-f1/driver-dnf | 0.71248 |
| rel-f1/driver-top3 | 0.83485 |
| rel-hm/user-churn | 0.70910 |
| rel-stack/user-badge | 0.89363 |
| rel-stack/user-engagement | 0.90876 |
| rel-trial/study-outcome | 0.78210 |

### Regression

| Task | MAE ↓ |
|---|---:|
| rel-amazon/item-ltv | 37.75406 |
| rel-amazon/user-ltv | 13.64107 |
| rel-avito/ad-ctr | 0.03148 |
| rel-event/user-attendance | 0.23353 |
| rel-f1/driver-position | 3.75505 |
| rel-hm/item-sales | 0.03527 |
| rel-stack/post-votes | 0.06219 |
| rel-trial/site-success | 0.32301 |
| rel-trial/study-adverse | 25.88958 |
