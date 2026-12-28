# RelFlow

[RelFlow](https://github.com/relflow/relflow) builds a neural model over typed, nested
records. Its models register from the
[`relflow-battlebots`](https://github.com/relflow/battlebots) package, which derives the
records from a task's database and trains one fixed configuration for each size of task.

| Model | Extra |
| --- | --- |
| `relflow-2026-11-04` | `relflow` |
| `relflow-2026-11-30` | `relflow` |
| `relflow-2026-12-31`, or `relflow-latest` | `relflow-20261231` |

## Running RelFlow

It needs Python 3.12, and a GPU is recommended:

```bash
uv sync --python 3.12 --all-packages --extra relflow-20261231
OMP_NUM_THREADS=1 uv run --all-packages --extra relflow-20261231 relarena \
    --model relflow-2026-12-31 \
    --datasets rel-f1 --tasks driver-dnf \
    --output relflow_driver_dnf.csv
```

Omit `--datasets` and `--tasks` to run all 21 RelBench v1 entity tasks.

The two extras pin different releases of relflow, so an environment has one or the other.
Neither can be combined with KurveRSC, which requires NumPy 1; RelFlow requires NumPy 2.

`relflow-2026-12-31` trains on an NVIDIA GPU with driver 580 or later, and on the CPU where
it finds none. The largest tasks need up to 13 GB of GPU memory, 48 GB of memory and 40 GB
of disk for temporary files. The longest, `rel-stack/post-votes`, takes about 11 hours on an
RTX 3090.
