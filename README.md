
<p align="center">
  <img alt="Prior Labs" src="https://raw.githubusercontent.com/PriorLabs/.github/refs/heads/main/logos/prior-logo-on-dark.png#gh-dark-mode-only" width="50%"/>
  <img alt="Prior Labs" src="https://raw.githubusercontent.com/PriorLabs/.github/refs/heads/main/logos/prior-logo-on-white.png#gh-light-mode-only" width="50%"/>
</p>

## RelArena-α: Open and Reproducible Benchmarking for Relational Learning

> [!TIP]
> **Looking for TabPFN-Rel?** TabPFN-Rel now has its own repository:
> [PriorLabs/tabpfn-rel](https://github.com/PriorLabs/tabpfn-rel).

---

| 📂 [Examples](examples) | 📊 [Leaderboard](https://huggingface.co/spaces/RelArena/leaderboard) | 🧩 [Add a Model](docs/adding-a-model.md) | 🗄️ [Your Own Database](docs/predictive-task.md) | 📄 [Model Report](https://arxiv.org/abs/2608.16319) |
|:---:|:---:|:---:|:---:|:---:|

---
</div>

**RelArena-α** is a unified framework for running and comparing baselines on
[RelBench v1](https://github.com/snap-stanford/relbench), standardizing data loading, evaluation
protocols, tuning regimes, and support for systems with custom tuning, inspired by established
tabular benchmarks such as [TabArena](https://tabarena.ai). It benchmarks the separately packaged
**[TabPFN-Rel](https://github.com/PriorLabs/tabpfn-rel)** model and provides the
**Relational Predictive Interface (RPI)** for prediction on your own database. What the framework contributes:

- **Reproducibility.** Every reported method re-run through explicit model and system APIs, with
  implementations aligned, bugs fixed, and missing training scripts reconstructed.
- **Tuning regimes.** Model submissions declare only a search space and are tuned by the
  framework; system submissions bring their own regime.
- **One data state.** Every method sees the same database state during training, tuning, and
  evaluation.
- **Strong baselines.** GNNs (GraphSAGE, RelGT, RelGNN), relational foundation models
  (RT-PluRel, RT-J), aggregation-based tabular methods (RDBLearn, TabPFN-Rel), and learning-free
  constant predictors.
- **Shared evaluation.** TabArena's `bencheval` for bootstrapped Elo, ranks,
  critical-difference diagrams, win rates, and normalized scores.
- **RPI.** Any compatible RelArena-α model applied to your own database in two lines of code, with the
  database and task specified in YAML.

> [!NOTE]
> **Current status: α-release**, targeted at researchers and early-adopting practitioners. This
> release focuses on RelBench v1's entity-level forecasting tasks, and its task coverage,
> baselines, API, and tuning regime will evolve with community feedback. Research code, not
> production-ready. The model report covering RelArena-α, TabPFN-Rel, and the RPI is available
> at [arXiv:2608.16319](https://arxiv.org/abs/2608.16319).

For predictions on your own database, see [TabPFN-Rel and RPI](#tabpfn-rel).

## 📊 Leaderboards

The tables below and the
[interactive leaderboard on Hugging Face](https://huggingface.co/spaces/RelArena/leaderboard)
update with every merged model submission.
Results cover **21 RelBench v1 tasks, 7 databases, seed 0**; see the
[checked-in results](baseline_results/results.csv).

Both views rank by **Elo (higher is better)**, anchored to the global constant predictor
at 1000. Intervals show the 2.5th–97.5th percentiles from 100 task bootstrap samples;
they do not measure variation across training seeds. The plots and tables show the same values.

<!-- BEGIN GENERATED LEADERBOARDS -->

![Models and models + systems: Elo ratings with 95% bootstrap intervals](docs/leaderboards.png)

**Models** (solid bars) use RelArena's standardized tuning regime. **Systems** (hatched bars) follow the same data states and evaluation protocol but bring their own tuning procedure. The left panel compares models; the right includes both models and systems. Each panel computes Elo separately, so the same method can have different ratings in the two panels. See [models and systems](docs/adding-a-model.md#model-or-system) for the submission contracts.

<details>
<summary><b>Models leaderboard table</b></summary>

| Rank | Method | Kind | Elo | 95% bootstrap interval |
|---:|---|---|---:|---:|
| 1 | tabpfn-rel-client-latest | Model | 2081.6 | 1969.6–2248.2 |
| 2 | relflow-latest | Model | 1995.1 | 1900.6–2138.2 |
| 3 | tabpfn-rel-client-2026-09-28 | Model | 1956.8 | 1901.5–2046.8 |
| 4 | rdblearn-latest | Model | 1930.3 | 1847.4–2060.6 |
| 5 | tabpfn-rel-local-latest | Model | 1914.1 | 1859.4–1987.7 |
| 6 | relflow-2026-11-04 | Model | 1870.2 | 1769.7–2004.9 |
| 7 | tabpfn-rel-client-2026-08-15 | Model | 1806.6 | 1748.8–1880.6 |
| 8 | nori-rel | Model | 1776.7 | 1692.6–1890.3 |
| 9 | tabpfn-rel-local-2026-08-15 | Model | 1722.7 | 1617.3–1814.8 |
| 10 | graphsage | Model | 1673.7 | 1560.3–1770.5 |
| 11 | relgt | Model | 1585.1 | 1457.3–1698.1 |
| 12 | relgnn-es | Model | 1540.0 | 1413.8–1659.1 |
| 13 | rdblearn-2026-08-15 | Model | 1538.3 | 1434.7–1613.9 |
| 14 | lightgbm | Model | 1366.1 | 1181.2–1516.1 |
| 15 | constant-per-entity | Model | 1275.6 | 1079.7–1426.8 |
| 16 | constant-global | Model | 1000.0 | 841.6–1066.2 |

</details>

<details>
<summary><b>Models + systems leaderboard table</b></summary>

| Rank | Method | Kind | Elo | 95% bootstrap interval |
|---:|---|---|---:|---:|
| 1 | tabpfn-rel-client-latest | Model | 2047.3 | 1942.3–2205.7 |
| 2 | relflow-latest | Model | 1989.6 | 1901.7–2116.4 |
| 3 | tabpfn-rel-client-2026-09-28 | Model | 1921.4 | 1860.4–2009.4 |
| 4 | kurversc-latest | System | 1909.5 | 1837.2–2029.5 |
| 5 | rdblearn-latest | Model | 1897.8 | 1811.1–2016.4 |
| 6 | tabpfn-rel-local-latest | Model | 1883.9 | 1826.5–1960.2 |
| 7 | relflow-2026-11-04 | Model | 1852.2 | 1772.3–1967.1 |
| 8 | rt-j | System | 1849.9 | 1733.2–1987.1 |
| 9 | rt-plurel | System | 1792.6 | 1707.5–1889.5 |
| 10 | tabpfn-rel-client-2026-08-15 | Model | 1792.6 | 1729.9–1872.0 |
| 11 | kurversc-2026-09-03 | System | 1777.4 | 1705.9–1858.4 |
| 12 | nori-rel | Model | 1746.7 | 1661.1–1866.4 |
| 13 | tabpfn-rel-local-2026-08-15 | Model | 1711.1 | 1605.8–1789.3 |
| 14 | graphsage | Model | 1658.1 | 1536.9–1751.8 |
| 15 | relgt | Model | 1564.4 | 1416.2–1671.8 |
| 16 | relgnn-es | Model | 1539.8 | 1422.9–1662.3 |
| 17 | rdblearn-2026-08-15 | Model | 1538.4 | 1427.4–1624.8 |
| 18 | lightgbm | Model | 1369.2 | 1160.8–1526.4 |
| 19 | constant-per-entity | Model | 1278.9 | 1070.0–1431.3 |
| 20 | constant-global | Model | 1000.0 | 835.3–1069.4 |

</details>

<!-- END GENERATED LEADERBOARDS -->

Only methods with results on every task enter a board. Self-reported reference numbers
(`_MR`) and exploratory runs are excluded; see [baseline results](baseline_results)
for the source files and provenance.

<details>
<summary><b>Regenerate the leaderboards</b></summary>

From a source checkout with the reporting extras installed:

```bash
uv sync --locked --all-packages --group cpu --extra leaderboard --extra plots
OMP_NUM_THREADS=1 uv run --no-sync python workflows/update_leaderboards.py
OMP_NUM_THREADS=1 uv run --no-sync python workflows/update_leaderboards.py --check
```

The script regenerates both tables, the joint plot and `docs/leaderboards.json` (read by the
leaderboard page) from `baseline_results/results.csv`.
`--check` reports stale generated content without changing files.

</details>

## ⚡ Quickstart

> [!TIP]
> Preview the whole task grid without downloading anything, then tune LightGBM on one task and
> write every evaluated config to a CSV.

```bash
pip install "relarena[lightgbm]"          # Python 3.11 or 3.12

relarena --list                           # the 21 RelBench v1 entity tasks; no download
relarena --model lightgbm --datasets rel-f1 --tasks driver-dnf --output results.csv
```

Actually running a task retrieves its RelBench database (several GB for the full v1 set), so use
`--list` first. On macOS, prefix every command with `OMP_NUM_THREADS=1`: torch and lightgbm
bundle separate `libomp` runtimes, and lightgbm segfaults if torch loads first
([LightGBM#6595](https://github.com/microsoft/LightGBM/issues/6595)). Linux is unaffected.

For a reproducible checkout, the CPU-only torch build, or the leaderboard and plotting extras
(which need the source checkout), see [Installation](#-installation) below.

## 🕹️ Use Cases

<details>
<summary><b>🏟️ Benchmark a method across RelBench v1</b> — CLI sweep or in-process loop</summary>

The CLI runs one model across many tasks in-process and writes every evaluated config to a
CSV:

```bash
relarena --model lightgbm --datasets rel-f1 --output results.csv
```

Each `(model, dataset, task, seed)` experiment is independent, so sweeps parallelize
trivially. The building blocks are all public: `run_experiment` executes one experiment,
`summary_to_dataframe` flattens it into the shared results schema, and concatenated frames
feed the leaderboard (needs the `leaderboard` extra):

```python
import pandas as pd

from relarena import discover_models

discover_models()  # registers built-in models and installed plugins
from relarena.evaluation import compute_leaderboard
from relarena_core.registry import registry
from relarena.results import summary_to_dataframe
from relarena.runner import run_experiment
from relarena.tasks import list_entity_tasks

frames = []
for spec in list_entity_tasks(["rel-f1"]):
    for model in ("constant-global", "lightgbm"):
        summary = run_experiment(
            registry.get(model), spec.dataset, spec.task, seed=0, n_trials=10
        )
        frames.append(summary_to_dataframe(summary))
board = compute_leaderboard(pd.concat(frames, ignore_index=True))
```

On a large-scale cluster, integrate that loop into your distributed backend of choice (a
SLURM array, Ray, ...): dispatch each experiment as one job, cache each job's result frame
keyed by `(model, dataset, task, seed, n_trials)`, and concatenate the cached frames for the
leaderboard. Warm the shared caches first (see the caching use case) so workers never pay the
preprocessing cost.

</details>

<details>
<summary><b>🧩 Add your own model</b> — the <code>fit</code> / <code>predict</code> contract plus a search space</summary>

We want the set of included baselines to be as representative as possible, so adding a method is
meant to be cheap. A built-in model is a folder under `packages/relarena/src/relarena/models/` implementing the
`RelArenaModel` contract (`fit` and `predict`) with a `SearchSpace`; an end-to-end
procedure implements `RelArenaSystem.run`. Decorate classes with
`@register_model(search_space=...)` or `@register_system` from `relarena_core`.
Discovery imports baseline packages automatically; there is no central model list.
`models/lightgbm/` is the smallest complete example to copy.

The full guide is [docs/adding-a-model.md](docs/adding-a-model.md): the layout, the datatypes
`fit` and `predict` receive, the tuning regime and its choices, where shared code goes,
optional dependencies, vendoring requirements, tests, and a checklist. Whether your method
enters as a **model submission** or a **system submission** is the one decision to make up
front; see [adding-a-model.md](docs/adding-a-model.md#model-or-system) and the *Models and
systems* toggle in [Details](#-details).

</details>

<a id="tabpfn-rel"></a>
<details>
<summary><b>🗄️ TabPFN-Rel: predict on your own database</b> — installation, RPI and examples</summary>

**TabPFN-Rel** uses TabPFN to predict outcomes from related tables. It is available
as a standalone package; you do not need the RelArena benchmark package to use it.

Start with the [Olist seller-churn cookbook](https://docs.priorlabs.ai/cookbook/relational_predictions_tabpfn_rel).
It walks through a real seven-table database, task definitions, fitting,
prediction, feature caching and comparison with simple baselines.

### Install

Requires Python 3.11 or 3.12. Choose a backend:

```bash
pip install "tabpfn-rel[api]"    # hosted TabPFN; no local GPU needed
pip install "tabpfn-rel[local]"  # local TabPFN; GPU recommended
```

The hosted backend requires tabpfn-client authentication. Local model access
follows TabPFN's setup instructions. Both extras install `relarena-core`, which
provides the shared runtime and Relational Predictive Interface (RPI).

### How it works

Define your tables, keys and timestamps in a database YAML file, and your target,
label SQL and temporal splits in a task YAML file. RPI constructs the training
labels. TabPFN-Rel aggregates related records with Deep Feature Synthesis (DFS)
and fits TabPFN on the resulting features. Feature generation respects the task's
time cutoffs, keeping future records out of the inputs.

TabPFN-Rel converts each relational prediction task into a flat table by exhaustively
aggregating along all join paths implied by the schema's primary-to-foreign-key relationships up
to a maximum depth *d* (deep feature synthesis, with *d* tuned per task over {2, 3, 4}). TabPFN-3
then predicts query labels in-context from labelled context rows. It inherits that core recipe
from RDBLearn and improves on it in four ways:

1. Improved tuning regime. The database used during tuning (the inner split) is frozen at the
   validation cut-off, mirroring the outer split's test cut-off, which resolves the data drift
   that previously occurred during tuning. Because RelArena-α automates tuning, every baseline
   now benefits from this.
2. Improved TFM backbone. TabPFN-3 replaces the previous set of backbones, and the number of
   rows fed into the model grows by an order of magnitude. Runtime stays comparable, thanks to
   the removed backbone-selection tuning axis and a more scalable architecture.
3. Support for text features. Text columns from the entity table are re-attached after
   featurization, which the hosted TabPFN-3 handles natively. Text is only available through the
   API, so the text-free `tabpfn-rel-local-2026-08-15` variant covers everyone who cannot use it.
4. Better context selection. A context-selection regime trading off recency against diversity
   across estimators replaces RDBLearn's random subsampling, at no additional runtime cost.
   Validation examples are also reused as additional context for test predictions, since recent
   examples are particularly informative on temporal forecasting tasks.

### Predict on your database

```python
from relarena_core.userdb import PredictiveContext, PredictiveQuery, PredictiveQuerySpec

spec = PredictiveQuerySpec.from_yaml("task.yaml", data_dir="data/")
fitted = PredictiveContext(spec).fit("tabpfn-rel-client-latest", n_trials=0)
query = PredictiveQuery(entities="all", at_timestamp="test_timestamp")
predictions = fitted.predict(query)
```

Use model name `tabpfn-rel-local-latest` for local inference. `n_trials=0` fits the
default configuration once; a positive budget enables temporal hyperparameter
tuning. RPI supports entity-level classification and regression. Choosing a
valid target and excluding fields unavailable at prediction time remain the
user's responsibility.

### Benchmark and compare models

Install `relarena[tabpfn-rel-api]` or `relarena[tabpfn-rel-local]` to run
TabPFN-Rel through the benchmark CLI. RelArena also supplies baseline models that
can use the same RPI task. Install the relevant baseline extras for comparisons.

### Documentation and examples

- [TabPFN-Rel package guide](https://github.com/PriorLabs/tabpfn-rel#readme): backend setup,
  model APIs and benchmarking commands.
- [RPI task guide](docs/predictive-task.md): database schemas, label SQL,
  temporal splits and feature caching.
- [Olist Python example](examples/olist_seller_churn.py): seller churn on the
  same dataset used in the cookbook.
- [RelBench task specifications](packages/relarena/src/relarena/userdb/relbench_v1):
  YAML examples for the 21 entity-level RelBench v1 tasks.

</details>

<details>
<summary><b>⚡ Precompute preprocessing caches</b> — optional, and worth it for DFS-heavy methods</summary>

Most competitive relational methods need hours of CPU-bound preprocessing per dataset before
training or inference: deep feature synthesis for flattening-based methods like RDBLearn and
TabPFN-Rel, graph materialization or tokenization for GNN-based methods like RelGNN and RelGT.
Running that inside a timed experiment is possible but impractical, because CPU-bound
preprocessing and GPU-bound training have different hardware requirements. RelArena-α therefore
permits methods to compute preprocessing artifacts once and cache them on disk before a run.

Caching is not required. RelArena provides an **optional, experimental** helper API in
[`relarena_core.cache`](packages/relarena-core/src/relarena_core/cache.py) for local paths, miss policies, private scratch
computation, and atomic publication. A method may ignore this API and implement caching
independently. The helper does not bring cache warming into a timed RelArena experiment;
preprocessing scripts still run separately, so their runtime is not currently included in the
recorded experiment timings.

Regardless of the mechanism, cache-generation code must be public, so that others can
reconstruct the caches and reviewers can inspect them for errors such as label leakage. Some
practical pointers:

- Load data through `RelBenchDatasetTask.inner_split()` and `outer_split()` so the validation
  and test phase boundaries remain intact.
- Let the preprocessing implementation own its keys, versions, serialization, and validation;
  include only inputs that actually determine the artifact.
- Treat pre-built stores as a convenience: always ship a runnable warmer that can reconstruct
  them.

The full implementation guidance and reference code live in
[docs/adding-a-model.md](docs/adding-a-model.md#4-pre-processing-cache).

**Configure the store** explicitly at the run entrypoint:

```python
run_experiment(..., cache_dir="~/relarena-cache")
```

Entrypoints also resolve these environment variables once:

- `RELARENA_CACHE_DIR`: the store directory.
- `RELARENA_DISABLE_CACHE`: set to any value to disable persistent caches.

`RELARENA_DISABLE_FEATURE_CACHE` remains as a deprecated alias for one release. The helper
API's store is an ordinary local directory; remote snapshot transport belongs to deployment
infrastructure rather than RelArena itself.

**Precompute (CPU).** Because `fit` and `predict` read (a miss raises), build the store up
front with a fill run. The DFS engine (`fastdfs`) runs on CPU and is memory-hungry on
wide-fan-out schemas, so run it on a large CPU node (many cores, ample RAM); everything after
it runs on the GPU (or the hosted TabPFN API), so precomputing keeps that CPU-heavy step off
those nodes. The workflow warms every RelBench v1 task:

```bash
RELARENA_CACHE_DIR=~/relarena-cache \
    uv run --all-packages --extra rdblearn python workflows/warm_feature_cache.py
```

It invokes `relarena.featurization.warm_cache` for both protocol splits and warms both
legitimate outer histories: train-only for RDBLearn and train+val for models that refit on
all labeled data. The three history groups (`inner`, `outer-train`, `outer-full`) are
independent. Their matrices never collide, and the two outer groups write the same outer
depth map. To spread one task over several machines, run the module once per `--group`
into separate directories and merge them.
The `tabpfn-rel` and `rdblearn` models share full-anchor, leak-safe-history
matrices whenever their actual inputs match; model-specific row selection and downstream
training do not affect the key. On a warm cache the evaluation reads Parquet only, with no RDB
build and no DFS. RelGNN, RelGT, and the RT systems expose independent runnable warmers at
`relarena.models.relgnn.warm_cache`, `relarena.models.relgt.warm_cache`, and
`relarena.models.rt.warm_cache`.

**Runnable demo.** [TabPFN-Rel’s caching example](examples/tabpfn_rel_caching.py) fits one
RelBench task with and without a precomputed cache, reports both timings, and checks the
outputs are identical. On `rel-f1/driver-dnf` it turns roughly 409s into roughly 12s. Its
header includes a CPU-only mode (`RELARENA_EXAMPLE_SKIP_TFM=1`) that exercises the DFS and
cache path without a GPU.

</details>

<details>
<summary><b>📊 Aggregate results yourself</b> — leaderboards, plots, and reference baselines</summary>

[`baseline_results/`](baseline_results/) holds the release snapshot of the sweep over the 21
entity-level RelBench v1 tasks:

| File | Contents |
|---|---|
| `results.csv` | Every evaluated config of the release sweep (7 databases, 21 tasks, seed 0). Feed it to `compute_leaderboard`; pass `subset=` to filter which tasks the board covers. |
| `experiment_results.csv` | Same schema, for exploratory runs deliberately **excluded** from the default leaderboard (currently the experimental full-data-refit `relgnn` variant). |
| `reference_results.csv` | Per-task scores for methods **not reproduced in this pipeline**, transcribed from published model reports and flagged with a `_MR` (**model report**) suffix. |

`_MR` numbers are mostly self-reported and are often higher than the results reproduced through
RelArena; possible reasons are discussed in the forthcoming model report. With
few exceptions, these results are not comparable to RelArena-α runs and should only be used as
reference points. To rank or plot them anyway, load them with
`relarena.evaluation.load_reference_results` and pass the frame as `reference=`. See
[`baseline_results/README.md`](baseline_results/README.md) for per-method provenance and
[`baseline_results/SOURCES.md`](baseline_results/SOURCES.md) for every source token.

Aggregation runs on TabArena's `bencheval`, the evaluation library behind the TabArena
leaderboard. Given a RelArena results table, `relarena.evaluation.compute_leaderboard` computes
average ranks, bootstrapped Elo ratings with confidence intervals, pairwise win rates, and
normalized or baseline-relative scores (needs the `leaderboard` extra). Normalized-loss heatmaps
and the critical-difference diagram come from `relarena.evaluation.write_leaderboard_plots` with
the `plots` extra.

A board covers the tasks present in the frame you hand it, and any method without a result on
every one of them is dropped, with a warning naming it. `subset=` allows for creating custom
leaderboards computed on a restricted set of tasks. The filtering is run before the completeness
check mentioned above. `SUBSETS` ships two examples, allowing easy comparison on only
classification or regression tasks:

```python
from relarena.evaluation import compute_leaderboard

overall = compute_leaderboard(results)  # every task in the frame
classification = compute_leaderboard(results, subset="classification")
regression = compute_leaderboard(results, subset="regression")
```

In addition to providing a registry of example subsets, it is also easy to define custom
filters using `lambda` functions:

```python
board = compute_leaderboard(results, subset=lambda d: d["dataset"] == "rel-f1")
```

The `subset` argument of `write_leaderboard_plots` works analogously.

</details>

## 🪄 Installation

> [!IMPORTANT]
> Requires Python **3.11 or 3.12**. Installing from source additionally needs
> [uv](https://docs.astral.sh/uv/getting-started/installation/). RelArena pins `relbench`
> exactly, because the RelBench package version *is* the data version.

<details>
<summary><b>📦 From PyPI</b> — use RelArena as a library or CLI</summary>

```bash
pip install relarena                    # core: runner, tuner, registry, baselines, RPI
pip install "relarena[lightgbm]"        # plus one baseline's extra
```

No `--pre` flag is needed while the α-release is the only published version. The core install
carries torch, and the PyPI wheel is the CUDA build, so expect a multi-GB download; install from
source with `--group cpu` for the CPU-only build. The `leaderboard` and `plots` extras do **not**
resolve under pip, because `bencheval` is pulled from git rather than PyPI; use the source
checkout for those.

</details>

<details>
<summary><b>🌱 From source</b> — clone, sync, test</summary>

```bash
git clone https://github.com/PriorLabs/relarena.git
cd relarena
uv sync --all-packages                          # the dev group (pytest, ruff, ...) installs by default
OMP_NUM_THREADS=1 uv run --all-packages pytest  # the prefix is required on macOS; harmless elsewhere
```

Add `--group cpu` for the CPU-only torch build instead of the CUDA one, and
`--extra leaderboard --extra plots` for the reporting stack (`bencheval` resolves from git here,
pinned by `uv.lock`).

</details>

<details>
<summary><b>🛠️ Developer setup</b> — everything, plus pre-commit</summary>

The two installable packages under `packages/`, `relarena` and `relarena-core`,
share this workspace and lockfile. [TabPFN-Rel](https://github.com/PriorLabs/tabpfn-rel)
is developed separately and installed from PyPI through the model extras.

```bash
uv sync --all-packages --group dev --group cpu --extra leaderboard --extra plots
uv run --all-packages pre-commit install
```

Before opening a pull request:

```bash
uv run --all-packages ruff format --check .
uv run --all-packages ruff check .
OMP_NUM_THREADS=1 uv run --all-packages pytest
uv build --all-packages
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and, for agent-facing notes, [AGENTS.md](AGENTS.md).

</details>

<details>
<summary><b>🧱 Baseline dependencies</b> — one extra per baseline, plus two special cases</summary>

Each baseline carries its own extra, and every heavy dependency is imported only when it runs, so
registering a method works without its extra installed.

| Extra | Baselines | Notes |
|---|---|---|
| `lightgbm` | LightGBM | CPU only |
| `kurversc` | [KurveRSC](docs/models/kurversc.md) | GraphReduce configuration search + CatBoost; CPU only |
| `relflow` | [RelFlow](docs/models/relflow.md) | neural model over raw relational records; Python 3.12, GPU recommended |
| `rdblearn` | RDBLearn | DFS (`fastdfs`) plus a local TabPFN; GPU recommended |
| `tabpfn-rel-local` | TabPFN-Rel (OSS) | installs `tabpfn-rel[local]`, text-free |
| `tabpfn-rel-api` | TabPFN-Rel (API) | DFS locally, fit and predict server-side; no GPU needed |
| `graphsage`, `relgnn`, `relgt` | GraphSAGE, RelGNN, RelGT | need PyG sampling wheels, see below |
| `rt` | [RT-PluRel, RT-J](docs/models/rt.md) | Linux x86-64 wheel, see below |
| `toqan-ds` | [Toqan-DS (LightGBM)](docs/models/toqan-ds.md) | DuckDB DFS v3+ + outcome history + LightGBM; CPU only |
| `toqan-ds-kumo` | [Toqan-DS (Kumo-Tabular-L)](docs/models/toqan-ds.md) | DuckDB DFS v3+ + text + Kumo-Tabular-L; GPU recommended |
| `leaderboard`, `plots` | (reporting only) | source checkout only, `bencheval` comes from git |

**GNN baselines: the PyG sampling wheels are not in the extras.** `graphsage`, `relgnn`, and
`relgt` build on RelBench's GNN stack (PyG + PyTorch Frame + a text embedder), pulled by their
extras. PyG **temporal (disjoint) neighbor sampling additionally needs `pyg-lib`** (plus
`torch-scatter` or `torch-sparse`; `torch-sparse` alone errors), which is deliberately *not*
declared: the right wheel depends on the target machine's torch/CUDA build (Linux and GPU only).
Install the matching wheels from the PyG index on the GPU machine, see
[docs/adding-a-model.md §6](docs/adding-a-model.md#6-optional-dependencies). End-to-end runs want
a GPU.

**RT-PluRel and RT-J: Linux x86-64 wheel, GPU strongly recommended.** The pinned
`relational-transformer` package provides a stable-ABI wheel for Linux x86-64, the platform
currently supported by RelArena's RT integration, and a GPU is strongly recommended for practical
fine-tuning runtimes.

```bash
uv sync --all-packages --extra rt                 # from a source checkout
pip install "relarena[rt]"         # from a release
```

</details>

## 📚 Details

<details>
<summary><b>🧭 How a run works</b> — splits, tuning procedure, and runtime policy</summary>

```
┌─ runner ───── models: tune -> select -> final fit -> test
│               systems: run(inner_split, outer_split) -> test
├─ tuner ────── model-only random search or fixed grid
├─ model ────── RelArenaModel: fit / predict + registered SearchSpace
├─ system ───── RelArenaSystem: owns the complete prediction procedure
└─ RelBench ─── censored splits, EntityTask, evaluation, metrics
```

**Tuning procedure.** Each method registers a search space in a standardized format together
with a default configuration. The search space is either sampled randomly, using the run seed,
or specified as a small fixed grid whose configurations are evaluated in a predefined order.
RelArena-α then performs tuning automatically: for each configuration it fits the method on the
inner split's training data and evaluates it on the corresponding validation data using the
task's primary metric. The configuration with the best validation score is selected and refit on
the outer split for final evaluation. The default configuration is refit under the same protocol,
so each method reports both an untuned and a tuned result. Methods additionally specify whether
the final fit combines the training and validation data or retains the validation split for
early stopping, following the protocol used in the corresponding publication. Search spaces may
not be tailored to individual datasets, except through coarse tiers based on dataset size.

**Nested temporal validation.** The database used during tuning (the inner split) is frozen at
the validation cut-off, mirroring how the final evaluation (the outer split) freezes it at the
test cut-off. This prevents access to post-boundary data and test labels, and it removes the
drift between tuning and evaluation regimes that made self-reported results incomparable. Within
the allowed database state, each method decides whether and how to enforce the finer timestamp of
every historical example; see [docs/temporal-validation.md](docs/temporal-validation.md) for the
complete guarantee and trade-off. The forthcoming model report discusses why those timestamp
boundaries are not yet standardized across methods.

**Runtime policy.** The current policy allows a maximum total runtime of 24 hours per task,
including preprocessing, measured on the largest tasks; moderately larger search spaces are
permitted on smaller tasks when their cost stays reasonable. The 24-hour limit is a ceiling, not a
target; all released baseline models except RelGT run for less than 12 hours even on the largest
tasks. Because equalizing tuning compute across methods remains unsolved, the α-release uses
documented, method-specific trial budgets chosen to approximately balance compute. See
[docs/tuning-regime.md](docs/tuning-regime.md), and the forthcoming model report for the full
budget rationale.

**What a run records.** A model keeps one result per trial, including its configuration,
metrics, optional predictions, and phase timings. A system records one final result with its test
metrics, optional predictions, and total runtime; it does not synthesize model-trial fields.
Leaderboard training time includes only the refit for runs with one default config;
otherwise it includes the selected trial's inner fit plus refit, not the full tuning sweep.
Raw inner-fold timings are retained in both cases.

</details>

<details>
<summary><b>🤖 Models and systems</b> — the two submission types and the registered inventory</summary>

Following TabArena, method submissions use one of two explicit contracts.

- A **model submission** follows the standardized tuning regime, which allows claims about
  isolated methodological effects. It only needs to declare a search space; RelArena-α controls
  configuration sampling, run scheduling, and selection of the final candidate. Search spaces may
  not be dataset-specific beyond coarse differentiations based on dataset size, and we provide
  them for all implemented methods, mirroring the authors' choices where possible.
- A **system submission** may use a custom tuning regime, such as Bayesian optimization or
  conditional search steps. Comparing systems with each other shows which end-to-end pipeline
  performs best under the same input, output, and time constraints. Between systems and models,
  final predictive performance is comparable, but efficiency and methodological improvements are
  not, because they may result from differences in the tuning regime.

This split accommodates novel research through system submissions while keeping reliable
research conclusions available from model submissions. Leaderboards should either exclude
systems (`compute_leaderboard(..., kinds={"model"})`) or rank both populations together with
systems clearly marked; publishing both boards side by side is the recommended presentation.

A system implements `RelArenaSystem.run` and receives the actual `InnerSplit` and `OuterSplit`
objects. It may use the inner split for selection or ignore it; RelArena only fixes the censored
inputs, hidden-label boundary, output shape, final evaluation, and total runtime accounting. See
[adding-a-model.md](docs/adding-a-model.md#model-or-system) for the contract.

This is the canonical inventory of registered methods. The release snapshot and the forthcoming
model report contain the rows marked **report**; the additional `relgnn` registration is retained
as an experimental final-fit variant.

| Registered identifier | Report-facing name | Family | Kind | Status | Final fit | Extra |
| --- | --- | --- | --- | --- | --- | --- |
| `constant-global` | Constant (global) | global constant | model | report | train + val | core |
| `constant-per-entity` | Constant (per-entity) | entity-wise constant | model | report | train + val | core |
| `lightgbm` | LightGBM | entity-only tabular | model | report | train + val | `lightgbm` |
| `kurversc-2026-09-03` | [KurveRSC](docs/models/kurversc.md) | learned GraphReduce feature plan + CatBoost | **system** | experimental | train + val | `kurversc` |
| `kurversc-2026-10-22` | [KurveRSC staged](docs/models/kurversc-staged.md) | generic staged GraphReduce search + CatBoost | **system** | 21 tasks | train + val | `kurversc` |
| `rdblearn-2026-08-15` | RDBLearn | DFS + tabular foundation model | model | report | train; val retained | `rdblearn` |
| `tabpfn-rel-local-2026-08-15` | TabPFN-Rel (OSS) | DFS + TabPFN-3 | model | report | train + val | `tabpfn-rel-local` |
| `tabpfn-rel-client-2026-08-15` | TabPFN-Rel (API) | DFS + hosted TabPFN-3 with text | model | report | train + val | `tabpfn-rel-api` |
| `tabpfn-rel-client-2026-09-18` | TabPFN-Rel (API) | depth-4 DFS + hosted TabPFN-3.5 with text, 200k context | model | pending evaluation | train + val | `tabpfn-rel-api` |
| `tabpfn-rel-client-2026-09-28` | TabPFN-Rel (API) | TabPFN-3.5 API, hurdle regression | model | 21 tasks | train + val | `tabpfn-rel-api` |
| `tabpfn-rel-local-2026-09-28` | TabPFN-Rel (local) | TabPFN-3.5 OSS (TF-IDF), hurdle regression | model | 21 tasks | train + val | `tabpfn-rel-local` |
| `relflow-2026-11-04` | [RelFlow](docs/models/relflow.md) | neural model over raw relational records | model | 21 tasks | train + val | `relflow` |
| `graphsage` | GraphSAGE | relational GNN | model | report | train + val | `graphsage` |
| `relgnn-es` | RelGNN | relational GNN | model | report | best-validation checkpoint | `relgnn` |
| `relgnn` | RelGNN full-data refit | relational GNN | model | experimental variant | train + val | `relgnn` |
| `relgt` | RelGT | relational transformer | model | report | best-validation checkpoint | `relgt` |
| `rt-plurel` | [RT-PluRel](docs/models/rt.md) | pretrained relational transformer, fine-tuned per task | **system** | report | train + val | `rt` |
| `rt-j` | [RT-J](docs/models/rt.md) | pretrained relational transformer, fine-tuned per task | **system** | 21 tasks | train + val | `rt` |
| `toqan-ds-lightgbm` | [Toqan-DS (LightGBM)](docs/models/toqan-ds.md) | DuckDB DFS v3+ + outcome history + LightGBM | model | pending evaluation | train + val | `toqan-ds` |
| `toqan-ds-kumo` | [Toqan-DS (Kumo-Tabular-L)](docs/models/toqan-ds.md) | DuckDB DFS v3+ + text + Kumo-Tabular-L | model | pending evaluation | train + val | `toqan-ds-kumo` |

The report presents `relgnn-es` simply as **RelGNN**, because that published-style
best-validation-checkpoint regime performed better in our runs. The regular `relgnn` identifier
remains available for experiments but is excluded from the default release leaderboard.

RT-PluRel, RT-J, and KurveRSC are registered **systems**. RT-PluRel and RT-J are the
[Relational Transformer](https://github.com/stanford-star/relational-transformer) fine-tuned on
the given task with the published
[`examples/finetune`](https://github.com/stanford-star/relational-transformer/tree/main/examples/finetune)
recipe; they differ only in the published checkpoint they warm-start from
(`stanford-star/rt-plurel`, pretrained on PluRel-generated synthetic data, and
`stanford-star/rt-j`, pretrained at scale on the Join corpus). See
[RT-PluRel and RT-J](docs/models/rt.md) for the recipe's source and the papers to cite. KurveRSC jointly selects a GraphReduce feature program and downstream
learner on the inner split, then freezes and replays that exact operation plan in its reporting
arm. Their protocols and configured values are documented in
[`models/rt/model.py`](packages/relarena/src/relarena/models/rt/model.py) and
[`models/kurversc/model.py`](packages/relarena/src/relarena/models/kurversc/model.py). Each produces one system row
with real test metrics and complete runtime, without a harness config or validation score.

Everything else per method lives at its source: install caveats in
[docs/adding-a-model.md §6](docs/adding-a-model.md#6-optional-dependencies) (the GNN baselines
need platform-specific PyG sampling wheels beyond their extras), excluded backends and cache
warmers in each model's docstring, and the complete implementation choices in the
[adding-a-model appendix](docs/adding-a-model.md#appendix--what-every-existing-model-chose).

</details>

<details>
<summary><b>🗂️ Repository structure</b> — where everything lives</summary>

```
relarena/
├── pyproject.toml         # virtual workspace and shared development tooling
├── uv.lock                # shared development lockfile
├── packages/
│   ├── relarena/          # benchmark CLI, named datasets, baselines, reporting
│   │   ├── pyproject.toml
│   │   ├── src/relarena/  # benchmark implementation and public API
│   │   └── tests/
│   └── relarena-core/     # contracts, temporal tuning, RPI, caching, optional DFS
│       ├── pyproject.toml
│       ├── src/relarena_core/
│       └── tests/
├── baseline_results/      # released results and reference numbers
├── docs/                  # model, tuning, temporal-validation and RPI guides
├── examples/              # benchmark and user-database demonstrations
└── workflows/             # cache warming, checksums and distribution/license audits
```

</details>

<details>
<summary><b>⚖️ License</b> — Apache-2.0, plus two things it does not settle</summary>

Apache-2.0 ([`LICENSE`](LICENSE), [`NOTICE`](NOTICE)). Two things the license on this code does
not settle, both worth reading before you rely on relarena:

- `tabpfn` and its model weights carry their own licenses. The code is Apache-2.0 from 9.0.0.
  The `tabpfn-rel-api` extra still allows 8.4 and later through `tabpfn-extensions`, and 8.x
  ships the Prior Labs License. The
  weights it downloads are licensed separately: TabPFN-2 weights under the Prior Labs License,
  which requires anyone distributing a product built on them to display "Built with
  PriorLabs-TabPFN", and TabPFN-2.5 weights under a non-commercial license. `tabpfn` is
  confined to the `rdblearn` and `tabpfn-rel-*` extras, so a plain install does not pull it.
- Datasets are not ours to license. RelArena-α redistributes no data, retrieving all databases
  at runtime through `relbench` under their respective upstream terms.

See [`docs/licensing.md`](docs/licensing.md) for what the license does and does not cover, and
[`NOTICE`](NOTICE) for third-party attribution.

</details>

## 📄 Citation

The model report covering RelArena-α, TabPFN-Rel, and the RPI is on arXiv as
[arXiv:2608.16319](https://arxiv.org/abs/2608.16319). If you use RelArena-α, TabPFN-Rel, or the
RPI, please cite:

> **Advancing Open and Reproducible Relational Learning: RelArena-α, TabPFN-Rel and RPI**
> Adrian Hayler, Klemens Flöge, Alan Arazi, Rishabh Ranjan, Jure Leskovec, Lennart Purucker,
> Frank Hutter, Noah Hollmann, and the Prior Labs Team. arXiv:2608.16319, 2026.

```bibtex
@misc{hayler2026advancingopenreproduciblerelational,
      title={Advancing Open and Reproducible Relational Learning: RelArena-$\alpha$, TabPFN-Rel and RPI},
      author={Adrian Hayler and Klemens Flöge and Alan Arazi and Rishabh Ranjan and Jure Leskovec and Felix Birkel and Brendan Roof and Anurag Garg and Kristina Collins and Lydia Sidhoum and Jonas Kübler and Siyuan Guo and Oscar Key and Jan Hendrik Metzen and Rylee Grace and David Salinas and Arthur Cahu and Simon Bing and Benjamin Jäger and Tuana Çelik and Mihir Manium and Vitor Monteiro and Jake Robertson and Jerry Chen and Eliott Kalfon and Tomás Pereda and Lilly Wehrhahn and Dominik Safaric and Tobias Schroeder and Georg Grab and Diana Kriuchkova and Clara Cornu and Philipp Singer and Nick Erickson and Vahid Balazadeh and Marie Salmon and Simone Alessi and Kürşat Kaya and Philipp Jund and Léo Grinsztajn and Yann LeCun and Bernhard Schölkopf and Madelon Hulsebos and Lennart Purucker and Sauraj Gambhir and Frank Hutter and Noah Hollmann},
      year={2026},
      eprint={2608.16319},
      archivePrefix={arXiv},
      primaryClass={cs.LG},
      url={https://arxiv.org/abs/2608.16319},
}
```

RelArena-α redistributes no data, retrieving every database at runtime through
[RelBench](https://github.com/snap-stanford/relbench), so please also cite RelBench when you
report results on these tasks.

<details>
<summary><b>🙏 Acknowledgements</b> — EuroHPC LUMI and the EU-funded ELLIOT project</summary>

We acknowledge the EuroHPC Joint Undertaking for awarding this project access to the EuroHPC
supercomputer LUMI, hosted by CSC (Finland) and the LUMI consortium through a EuroHPC Regular
Access call.

This work was supported by European Union's Horizon Europe research and innovation programme
under grant agreement number 101214398 (ELLIOT).

**Disclaimer:** Funded by the European Union. Views and opinions expressed are however those of
the author(s) only and do not necessarily reflect those of the European Union or the European
Commission. Neither the European Union nor the European Commission can be held responsible for
them.

</details>
