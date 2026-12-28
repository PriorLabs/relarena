# RelFlow

[RelFlow](https://github.com/relflow/relflow) builds a neural model over typed, nested
records. Its models register from the
[`relflow-battlebots`](https://github.com/relflow/battlebots) package, which derives the
records from a task's database and trains one fixed configuration for each size of task.

| Model | Extra |
| --- | --- |
| `relflow-2026-11-04` | `relflow` |
| `relflow-2026-11-30` | `relflow` |

## Running RelFlow

It needs Python 3.12, and a GPU is recommended:

```bash
uv sync --python 3.12 --all-packages --extra relflow
OMP_NUM_THREADS=1 uv run --all-packages --extra relflow relarena \
    --model relflow-2026-11-30 \
    --datasets rel-f1 --tasks driver-dnf \
    --output relflow_driver_dnf.csv
```

Omit `--datasets` and `--tasks` to run all 21 RelBench v1 entity tasks. The `relflow` extra
cannot be combined with KurveRSC, which requires NumPy 1; RelFlow requires NumPy 2.
