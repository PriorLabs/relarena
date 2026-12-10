# Kronecker-2B (OuterProduct)

`kronecker-2b` is OuterProduct's Kronecker-2B, a `RelArenaSystem`: it writes
each entity's relational history as text and fine-tunes LoRA adapters on
[Qwen3.5-2B](https://huggingface.co/Qwen/Qwen3.5-2B) (revision `15852e8c`) to
answer the task's yes/no question. It supports binary classification only.

## Procedure

Every task runs the same procedure; nothing is set per task.

- **Prompt.** Every table and column of the censored database, serialized from
  the rows dated before the prediction time. The prompt opens with the task's
  question (the RelBench task class's docstring) and shows the task's own label,
  computed by the task class's `make_table` from the censored rows, at the 20
  windows before the prediction time. Every value is kept whole, except in the
  largest size class, which trains on a sample sized by tokens: there the
  entity's own values are cut at 500 characters and other rows' at 120. A number
  column that is zero in most of its table's rows has its zeros left out, and
  summaries give its non-zero mean. The model scores the option letters at the
  last token.
- **Size classes**, by the task's labelled rows (train ∪ val):

  | Labelled rows | Batch | Learning rate | Seeds | Length pick |
  | --- | --- | --- | --- | --- |
  | < 10k | 32 | 2e-5 | 8 | up to 6 epochs |
  | 10k–50k | 32 | 2e-5 | 8 | up to 2 epochs |
  | 50k–500k | 64 | 3e-5 | 1 | up to 2 epochs |
  | ≥ 500k | 128 | 4e-5 | 1 | none |

- **Length pick on the inner split.** Each seed trains on the inner train table
  and scores validation NLL 8 times (on at most 8,192 validation rows); the
  training length is the update with the lowest seed-mean validation NLL.
- **Refit on train ∪ val** for that length, measured in epochs. The largest class
  has no pick: one pass over a seeded sample sized so that preparation, the pass
  and test scoring take 22 hours at fixed planning rates (18.7k training and 38k
  scoring tokens per second).
- **Prediction.** The seeds' Yes-versus-No log-odds on the masked test table are
  averaged with equal weight, then passed through a sigmoid.
- No class weights. LoRA rank 32 on every language-model linear, AdamW with 5%
  linear warmup and linear decay, weight decay 0.01.
- `time_limit` is not read: the run's size is a function of the task, so a run is
  the same on any GPU and reproducible from its seed.

Serialization and tokenization run inside `run`, on the host's CPUs; there is no
separate cache warmer.

## Runtime

Every task finishes end to end in under 24 hours on one NVIDIA RTX PRO 6000
Blackwell Server Edition (96 GB), with 32–48 host vCPUs and 180–256 GiB of RAM.

## Installation and use

```bash
uv sync --all-packages --extra kronecker
uv run --all-packages --extra kronecker relarena \
    --model kronecker-2b \
    --datasets rel-f1 \
    --tasks driver-top3 \
    --output kronecker_driver_top3.csv
```

The extra pins the versions the runs were measured with. One CUDA GPU is
required; the weights download from the Hugging Face Hub on first use.
