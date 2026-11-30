"""Native relflow fit/predict execution for fixed size-tier recipes.

Only this execution module imports relflow and its optional neural dependencies.
The harness supplies the phase database, label tables and execution budget.
"""

from __future__ import annotations

import copy
import gc
import math
import tempfile
import time
from collections.abc import Iterator
from dataclasses import dataclass, replace
from datetime import timedelta
from functools import partial
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lightning.pytorch as lit
import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq
import relflow as rf
import torch
import yaml
from relbench.base import Database, EntityTask, Table, TaskType

from . import raw, targets
from .context import Context, infer, materialize

if TYPE_CHECKING:
    from lightning.pytorch.utilities.types import STEP_OUTPUT

    from .history import History


ENCODER = "sentence-transformers/all-MiniLM-L6-v2"
ENCODER_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
ENCODER_FILES = (
    "config.json",
    "model.safetensors",
    "special_tokens_map.json",
    "tokenizer.json",
    "tokenizer_config.json",
    "vocab.txt",
)
# Tokens read per text value under schema V7.
TEXT_TOKENS = 128


@dataclass(frozen=True)
class Policy:
    """How a fit decides where training ends and which weights it keeps.

    stop=None keeps the final weights, or with ``average`` the mean readout of every
    snapshot. "entropy" (binary tasks) stops at the first per-pass snapshot whose mean
    predictive entropy on the rows being predicted falls to ``ENTROPY_RATIO`` times the
    first snapshot's and reads out that snapshot, or with ``average`` the mean of
    snapshots 1..k; it needs no labels, so it runs when predicting. "holdout" withholds
    recent anchors from training (see ``holdout``), validates on them about every half
    pass, stops after ``patience`` validations without a lower loss, and rolls back to
    the best validated weights.
    """

    stop: str | None = None
    average: bool = False
    holdout: float = 0.05
    patience: int = 8

    @classmethod
    def parse(cls, recipe: dict[str, Any]) -> Policy:
        """Read and validate a recipe's stopping and readout settings."""
        stop = recipe.get("stop")
        if stop not in (None, "entropy", "holdout"):
            raise ValueError(
                f"recipe stop must be null, 'entropy' or 'holdout', got {stop!r}."
            )
        readout = recipe.get("readout", "last")
        if readout not in ("last", "average"):
            raise ValueError(
                f"recipe readout must be 'last' or 'average', got {readout!r}."
            )
        holdout = recipe.get("holdout", 0.05)
        if (
            isinstance(holdout, bool)
            or not isinstance(holdout, (int, float))
            or not 0 < holdout < 0.5
        ):
            raise ValueError(f"recipe holdout must lie in (0, 0.5), got {holdout!r}.")
        patience = recipe.get("patience", 8)
        if type(patience) is not int or patience < 1:
            raise ValueError(
                f"recipe patience must be a positive integer, got {patience!r}."
            )
        return cls(stop, readout == "average", float(holdout), patience)


# The entropy stop's threshold, as a share of the first snapshot's mean entropy.
ENTROPY_RATIO = 0.8
# Held-out anchors validated: below the floor the loss is too noisy to stop by; above
# the cap, each validation costs more than it resolves. At most a quarter of anchors.
HOLDOUT_ROWS = (1000, 20_000)
# Snapshots per pass in a pass-budgeted fit: a stopping rule can then land inside the
# first pass, where tasks that memorize fast peak.
SNAPSHOTS_PER_PASS = 2
# A probed micro-batch must leave this share of device memory free for the unlucky
# batch.
HEADROOM = 0.8
MIN_BATCH = 8


@dataclass
class Fitted:
    """Trained model, fixed structure, owned scratch directory and inference policy."""

    model: Any
    structure: raw.Task
    directory: Any
    seed: int
    accelerator: str
    precision: str
    batch_size: int
    execution: dict[str, Any]
    history: History | None = None
    policy: Policy = Policy()
    # Snapshot weights a prediction-time policy reads out, in training order.
    snapshots: list[dict[str, Any]] | None = None


class Snapshots(lit.Callback):
    """Keep the inference weights (EMA averages when present) at fixed optimizer steps.

    A snapshot is taken whenever the step modulo ``every`` is one of ``offsets``, so a
    pass can hold several. With a constant LR, the snapshot at step s is the model a
    run stopping at s would produce, so one fit traces its whole stopping curve. Frozen
    parameters never change and are not copied, so load a snapshot with
    ``strict=False``. A run that stops between snapshots keeps its final weights as the
    last one.
    """

    def __init__(self, every: int, ema: Any | None, offsets: tuple[int, ...]):
        """Set the snapshot spacing and offsets and the EMA source."""
        self.every = every
        self.offsets = offsets
        self.ema = ema
        self.states: list[dict[str, Any]] = []
        self.steps: list[int] = []
        self.frozen: set[str] = set()

    def on_train_start(
        self, trainer: lit.Trainer, pl_module: lit.LightningModule
    ) -> None:
        """Note the frozen parameters, which snapshots do not copy."""
        self.frozen = {
            name
            for name, value in pl_module.named_parameters()
            if not value.requires_grad
        }

    def on_train_batch_end(
        self,
        trainer: lit.Trainer,
        pl_module: lit.LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Snapshot on scheduled steps."""
        if trainer.global_step % self.every in self.offsets:
            self.take(trainer, pl_module)

    def on_train_end(
        self, trainer: lit.Trainer, pl_module: lit.LightningModule
    ) -> None:
        """Keep the final weights unless their step already has a snapshot."""
        self.take(trainer, pl_module)

    def discard(self, step: int) -> None:
        """Drop snapshots after ``step``, which a resumed fit will train again."""
        kept = [i for i, taken in enumerate(self.steps) if taken <= step]
        self.states = [self.states[i] for i in kept]
        self.steps = [self.steps[i] for i in kept]

    @torch.no_grad()
    def take(self, trainer: lit.Trainer, pl_module: lit.LightningModule) -> None:
        """Record a CPU copy of the non-frozen inference weights."""
        step = int(trainer.global_step)
        # Accumulated micro-batches share one optimizer step; keep one snapshot per
        # step.
        if step == 0 or (self.steps and self.steps[-1] == step):
            return
        state = {
            k: v.detach().to("cpu", copy=True)
            if isinstance(v, torch.Tensor)
            else copy.deepcopy(v)
            for k, v in pl_module.state_dict().items()
            if k not in self.frozen
        }
        if self.ema is not None:
            for name, value in self.ema.average.items():
                if name in state:
                    state[name] = value.detach().to("cpu", copy=True)
        self.states.append(state)
        self.steps.append(step)


class Deadline(lit.Callback):
    """Stop gracefully once the remaining budget only covers the work after training.

    ``after(rate)`` gives the seconds that work needs when training runs at ``rate``
    rows per second: choosing a snapshot, then materializing and reading out the
    prediction rows. The first batch carries compilation and warm-up, so the rate is
    measured from the second.
    """

    def __init__(self, deadline: float, rows: int, after: Any):
        """Set the monotonic deadline, rows per optimizer step and ``after``."""
        self.deadline = deadline
        self.rows = rows
        self.after = after
        self.mark: tuple[float, int] | None = None

    def on_train_start(
        self, trainer: lit.Trainer, pl_module: lit.LightningModule
    ) -> None:
        """Restart the rate measurement."""
        self.mark = None

    def on_train_batch_end(
        self,
        trainer: lit.Trainer,
        pl_module: lit.LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Stop training once the post-training work would overrun the deadline."""
        now = time.monotonic()
        if self.mark is None:
            self.mark = (now, trainer.global_step)
            stop = now >= self.deadline
        else:
            start, first = self.mark
            done = trainer.global_step - first
            stop = (
                done > 0
                and now + self.after(done * self.rows / (now - start)) >= self.deadline
            )
        if stop:
            trainer.should_stop = True


class Resume(lit.Callback):
    """Save the full training state every ``every`` optimizer steps.

    The saved state lets a fit restart after running out of memory.
    """

    def __init__(self, every: int, path: Path):
        """Checkpoint to ``path`` every ``every`` optimizer steps."""
        self.every = every
        self.path = path
        self.step = 0

    def on_train_batch_end(
        self,
        trainer: lit.Trainer,
        pl_module: lit.LightningModule,
        outputs: STEP_OUTPUT,
        batch: Any,
        batch_idx: int,
    ) -> None:
        """Replace the checkpoint at each new multiple of ``every`` steps."""
        step = trainer.global_step
        if step and step % self.every == 0 and step != self.step:
            pending = self.path.with_suffix(".pending")
            trainer.save_checkpoint(pending)
            pending.replace(self.path)
            self.step = step


def schema(
    structure: raw.Task,
    config: dict[str, Any],
    *,
    store: Path | None = None,
    history: History | None = None,
) -> dict[str, Any]:
    """Apply independent root, branch and target settings from the frozen recipe."""
    version = targets.version(config)
    model = raw.model(structure)
    if version == 7:
        if history is None:
            raise ValueError("Schema V7 requires its fitted outcome history.")
        model["fields"].update(history.fields(structure))
    recipe = config["recipe"]
    root_cross = recipe.get("root_cross", False)
    branch_cross = recipe.get("branch_cross", False)
    if type(root_cross) is not bool or type(branch_cross) is not bool:
        raise ValueError("root_cross and branch_cross must be booleans.")
    if root_cross:
        model["cross"] = True
    encoders: dict[str, str] = {}
    model.update(
        {
            key: recipe[key]
            for key in ("d_model", "n_layers", "n_heads", "ffnx", "dropout")
        }
    )

    def configure(fields: dict[str, Any], depth: int) -> None:
        for name, field in fields.items():
            if field["type"] == "dateparts":
                field["type"] = "period"
                field["parts"] = field.pop("dateparts")
            if field.pop("mask", False) is True:
                field["predict"] = True
            field["ffnx"] = recipe["ffnx"]
            if field["type"] == "branch":
                if branch_cross:
                    field["cross"] = True
                field.update(
                    {
                        "length": config["caps"]["outer" if depth == 0 else "inner"],
                        "overflow": "random",
                        "n_layers": recipe["branch_layers"],
                        "n_heads": recipe["branch_heads"],
                        "ffnx": recipe["branch_ffnx"],
                        "dropout": recipe["branch_dropout"],
                        "hide": recipe["branch_mask"],
                        "reduction": {
                            "type": "attention",
                            "n_outputs": recipe["branch_outputs"],
                        },
                    }
                )
                if history is not None and depth == 0 and name == history.history:
                    field.update(length=None, overflow=None)
                configure(field["fields"], depth + 1)
            elif name == "target":
                field.update(
                    {
                        "n_linear": recipe["decoder_layers"],
                        "n_heads": recipe["decoder_heads"],
                        "ffnx": recipe["decoder_ffnx"],
                        "dropout": 0.0,
                    }
                )
                if field["type"] in {"number", "ordinal"}:
                    field["objective"] = recipe["objective"]
            else:
                field["hide"] = recipe["mask"]
                if field["type"] == "text":
                    if version == 7:
                        field["max_length"] = TEXT_TOKENS
                    identifier = field["model"]
                    if identifier not in encoders:
                        from huggingface_hub import snapshot_download

                        if identifier != ENCODER:
                            raise ValueError(
                                "relflow has no frozen revision for text encoder "
                                f"{identifier!r}."
                            )
                        # The local snapshot fixes weights and tokenizer together;
                        # acquiring it belongs to this fit's preparation clock.
                        encoders[identifier] = snapshot_download(
                            repo_id=identifier,
                            revision=ENCODER_REVISION,
                            allow_patterns=list(ENCODER_FILES),
                        )
                    field["model"] = encoders[identifier]
                    field["encoder_rms"] = True
                    if store is not None:
                        field["store"] = str(store)
                        field["cache"] = config["execution"]["text_token_cache"]
                        field["resident"] = config["execution"]["text_resident_mib"]
                if recipe["jitter"] and field["type"] in {
                    "number",
                    "vector",
                    "period",
                    "text",
                    "duration",
                    "ordinal",
                }:
                    field["jitter"] = {"add": recipe["jitter"]}

    configure(model["fields"], 0)
    visibility = recipe.get("history_hide")
    if history is not None and visibility is not None:
        # Label-history inputs carry the strongest per-entity signal; their
        # visibility is set apart from the generic leaf and branch masking.
        for name in history.inputs():
            field = model["fields"][name]
            field["hide"] = visibility
            if field["type"] == "branch":
                for leaf in field["fields"].values():
                    leaf["hide"] = visibility
    if history is not None:
        from .history import add_index, position_events

        # Twigs have no leaf embedding, mask, or decoder settings.
        position_events(model["fields"], structure.branches)
        add_index(model["fields"][history.history]["fields"], "known_at", "days")
    return model


def batches(path: Path) -> Iterator[pa.RecordBatch]:
    """Reopen the source in bounded record batches for each loader pass."""
    yield from pq.ParquetFile(path).iter_batches(batch_size=8192, use_threads=False)


def loader(
    model: Any,
    path: Path,
    seed: int,
    settings: dict[str, Any],
    *,
    predict: bool,
    history: History | None = None,
    validate: Path | None = None,
) -> Any:
    """Keep source buffers and worker queues bounded by the tier settings."""
    split = "predict" if predict else "train"
    workers = settings["workers"] if torch.cuda.is_available() else 0
    sources = {split: partial(batches, path)}
    shuffle = {split: not predict}
    if validate is not None:
        sources["validate"] = partial(batches, validate)
        shuffle["validate"] = False
    options = {}
    if not predict and history is not None and history.hurdle is not None:
        from .hurdle import Bins, positive_target

        # Validation scores the same target the model trains on: bin indices for a
        # Bins head, zero states for a hurdle.
        target = (
            history.hurdle.preprocessor()
            if isinstance(history.hurdle, Bins)
            else positive_target
        )
        options["preprocessor"] = {stratum: target for stratum in sources}
    return rf.ArrowDataModule(
        **options,
        model=model,
        **sources,
        seed=seed,
        shuffle=shuffle,
        shuffle_rows=settings["shuffle_rows"],
        num_workers=workers,
        persistent_workers=bool(workers and settings["persistent_workers"]),
        prefetch_factor=settings["prefetch_factor"],
        multiprocessing_context="spawn" if workers else None,
        pin_memory=False,
        retain=("__row_position",),
    )


def concatenate(parts: list[Path], output: Path) -> int:
    """Write the parts in order as one source with consecutive row positions."""
    writer, offset = None, 0
    try:
        for path in parts:
            for batch in pq.ParquetFile(path).iter_batches(batch_size=8192):
                table = pa.Table.from_batches([batch])
                table = table.set_column(
                    table.schema.get_field_index("__row_position"),
                    "__row_position",
                    pa.array(np.arange(offset, offset + len(table), dtype=np.int64)),
                )
                if writer is None:
                    writer = pq.ParquetWriter(output, table.schema)
                writer.write_table(table)
                offset += len(table)
    finally:
        if writer is not None:
            writer.close()
    return offset


def holdout(
    frame: Any, task: EntityTask, fraction: float, seed: int
) -> np.ndarray | None:
    """Anchors withheld from training and validated, about ``fraction`` of all.

    Test anchors are later rows of entities seen in training, so held-out rows come
    from the most recent anchors, and every recent anchor of a drawn entity is held out
    with the others: no training row of that entity is later than one of its held-out
    rows. Other entities' contemporaneous anchors stay in training.
    """
    target = min(max(round(fraction * len(frame)), HOLDOUT_ROWS[0]), HOLDOUT_ROWS[1])
    if target > len(frame) // 4:
        return None
    times = frame[task.time_col].to_numpy()
    recent = np.argsort(times, kind="stable")[-4 * target :]
    _, inverse, counts = np.unique(
        frame[task.entity_col].to_numpy()[recent],
        return_inverse=True,
        return_counts=True,
    )
    order = np.random.default_rng(seed).permutation(len(counts))
    chosen = np.zeros(len(counts), dtype=bool)
    chosen[order[np.cumsum(counts[order]) <= target]] = True
    picked = np.zeros(len(frame), dtype=bool)
    picked[recent[chosen[inverse]]] = True
    return picked if picked.sum() >= target // 2 else None


def entropies(readouts: list[np.ndarray]) -> list[float]:
    """Mean predictive entropy of each snapshot over the predicted rows.

    A 1-D readout holds binary probabilities; a 2-D readout holds a Bins head's
    categorical distribution per row.
    """
    values = []
    for probabilities in readouts:
        if probabilities.ndim == 2:
            q = np.clip(probabilities, 1e-12, 1.0)
            values.append(float(-(probabilities * np.log(q)).sum(axis=1).mean()))
            continue
        q = np.clip(probabilities, 1e-6, 1 - 1e-6)
        values.append(float(-(q * np.log(q) + (1 - q) * np.log1p(-q)).mean()))
    return values


def sizes(array: pa.Array | pa.ChunkedArray) -> np.ndarray:
    """Records per row across every nested collection: what drives a batch's memory."""
    if isinstance(array, pa.ChunkedArray):
        array = array.combine_chunks()
    kind = array.type
    if pa.types.is_list(kind) or pa.types.is_large_list(kind):
        counts = (
            pc.fill_null(pc.list_value_length(array), 0)
            .to_numpy(zero_copy_only=False)
            .astype(np.int64)
        )
        child = pc.list_flatten(array)
        if len(child):
            parents = pc.list_parent_indices(array).to_numpy(zero_copy_only=False)
            counts += np.bincount(
                parents, weights=sizes(child), minlength=len(array)
            ).astype(np.int64)
        return counts
    if pa.types.is_struct(kind):
        total = np.zeros(len(array), dtype=np.int64)
        for index in range(kind.num_fields):
            total += sizes(array.field(index))
        return total
    return np.zeros(len(array), dtype=np.int64)


def probe(
    schema_path: Path,
    source: Path,
    directory: Path,
    batch: int,
    recipe: dict[str, Any],
    settings: dict[str, Any],
    history: History | None,
    seed: int,
    precision: str,
) -> int:
    """Largest micro-batch up to ``batch`` that trains the heaviest rows with headroom.

    A random batch understates memory because collection widths vary per batch, so the
    probe trains two steps on the rows with the most nested records instead.
    """
    heaviest = None
    for record in pq.ParquetFile(source).iter_batches(batch_size=8192):
        table = pa.Table.from_batches([record])
        weight = np.zeros(len(table), dtype=np.int64)
        for column in table.columns:
            weight += sizes(column)
        table = table.append_column("__weight", pa.array(weight))
        heaviest = table if heaviest is None else pa.concat_tables([heaviest, table])
        if len(heaviest) > batch:
            heaviest = heaviest.take(
                np.argsort(-heaviest["__weight"].to_numpy(), kind="stable")[:batch]
            )
    path = directory / "probe.parquet"
    pq.write_table(heaviest.drop_columns(["__weight"]), path)
    total = torch.cuda.get_device_properties(0).total_memory
    micro = batch
    while True:
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        model = rf.Model.from_yaml(schema_path, batch_size=micro)
        try:
            model.fit(
                loader(
                    model,
                    path,
                    seed,
                    {**settings, "workers": 0},
                    predict=False,
                    history=history,
                ),
                learning_rate=recipe["learning_rate"],
                weight_decay=recipe["weight_decay"],
                fused=True,
                ema_decay=None,
                early_stopping=False,
                rollback=False,
                max_steps=2,
                accelerator="gpu",
                devices=1,
                precision=precision,
                gradient_clip_val=recipe.get("gradient_clip_val", 0.25),
                deterministic=False,
                default_root_dir=str(directory / "probe"),
                logger=False,
                enable_checkpointing=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                limit_val_batches=0,
            )
            fits = torch.cuda.max_memory_reserved() <= HEADROOM * total
        except torch.cuda.OutOfMemoryError:
            fits = False
        del model
        gc.collect()
        torch.cuda.empty_cache()
        if fits:
            return micro
        if micro // 2 < MIN_BATCH:
            raise RuntimeError(
                f"relflow cannot train even {micro} of the heaviest rows within "
                f"{HEADROOM:.0%} of device memory."
            )
        micro //= 2


def fit(
    task: EntityTask,
    db: Database,
    train_table: Table,
    config: dict[str, Any],
    *,
    seed: int,
    time_limit: float | None,
    namespace: str = "database",
    phase: str | None = None,
) -> Fitted:
    """Fit all available labels, retaining validation anchors' frozen history.

    Training runs for ``passes`` over the anchors, or with ``max_steps`` up to that many
    optimizer steps, ended earlier by holdout early stopping. The fit and its prediction
    share one budget: the harness time limit or the preset's wall-clock share for this
    phase, whichever is shorter. Training stops gracefully when only the work after
    training still fits, keeping the weights it reached (or its best validated ones).
    """
    version = targets.version(config)
    if len(train_table) == 0:
        raise ValueError("relflow requires at least one training anchor.")
    if time_limit is not None and (not math.isfinite(time_limit) or time_limit <= 0):
        raise ValueError("relflow fit time_limit must be finite and positive.")
    started = time.monotonic()
    settings = config["execution"]
    limits = [] if time_limit is None else [time_limit]
    if settings.get("wall_hours") is not None:
        share = settings.get("inner_share", 0.5)
        if not 0 < share < 1:
            raise ValueError(
                f"execution inner_share must lie in (0, 1), got {share!r}."
            )
        # An unidentified phase may be the scored refit, so it takes the refit's share.
        limits.append(
            3600 * settings["wall_hours"] * (share if phase == "inner" else 1 - share)
        )
    budget = min(limits) if limits else None
    deadline = None if budget is None else started + budget
    recipe = config["recipe"]
    policy = Policy.parse(recipe)
    scratch = tempfile.TemporaryDirectory(prefix="relarena-relflow-")
    directory = Path(scratch.name)
    cutoff = task.dataset.val_timestamp
    context = Context.open(
        db,
        cutoff,
        directory,
        threads=settings["duckdb_threads"],
        memory_limit=settings["duckdb_memory_limit"],
        max_temp_directory_size=settings["duckdb_spill_limit"],
    )
    try:
        structure = infer(context, task, config, namespace=namespace)
        frame = train_table.df
        history = None
        if version == 7:
            from .history import History

            labels = pa.Array.from_pandas(frame[task.target_col])
            structure = replace(
                structure, target_kind=targets.kind(task.task_type, labels)
            )
            history = History.fit(
                context,
                task,
                train_table,
                structure,
                phase,
                ordinal_hurdle=recipe.get("ordinal_hurdle", True),
                number_hurdle=recipe.get("number_hurdle", True),
                bins=recipe.get("bins"),
            )
            context.freeze()
            history.prepare(context)
        # Intentional recency bias: every source pass ends with validation-period
        # anchors. The bounded loader shuffle preserves this bias in the EMA.
        # Their histories stay frozen at the validation boundary.
        stale = (frame[task.time_col] >= cutoff).to_numpy()
        held = (
            holdout(frame, task, policy.holdout, seed)
            if policy.stop == "holdout"
            else np.zeros(len(frame), dtype=bool)
        )
        if held is None:
            raise ValueError(
                "relflow holdout early stopping needs at least "
                f"{4 * HOLDOUT_ROWS[0]} training anchors spread over enough "
                f"entities, got {len(frame)} anchors; "
                "use passes without a holdout stop."
            )
        parts, holdouts = [], []
        for name, period in (("fresh", ~stale), ("stale", stale)):
            if name == "stale" and history is None:
                context.freeze()
            selected = frame.loc[period & ~held]
            if name == "fresh":
                selected = selected.sample(frac=1, random_state=seed)
            for kind, rows, sink in (
                ("train", selected, parts),
                ("holdout", frame.loc[period & held], holdouts),
            ):
                if not len(rows):
                    continue
                path = materialize(
                    context,
                    structure,
                    task,
                    Table(
                        rows,
                        train_table.fkey_col_to_pkey_table,
                        pkey_col=train_table.pkey_col,
                        time_col=train_table.time_col,
                    ),
                    directory / f"{kind}-{name}.parquet",
                    labelled=True,
                    deadline=deadline,
                    history=history,
                )
                sink.append(path)
        rows = concatenate(parts, directory / "train.parquet")
        validate = None
        if holdouts:
            validate = directory / "holdout.parquet"
            concatenate(holdouts, validate)
    finally:
        context.close()
    # Seconds per anchor to prepare inputs, which prediction pays again for its rows.
    prepare = (time.monotonic() - started) / len(train_table)
    schema_path = directory / "model.yaml"
    schema_path.write_text(
        yaml.safe_dump(
            schema(structure, config, store=directory / "text-store", history=history),
            sort_keys=False,
        )
    )
    cuda = torch.cuda.is_available()
    accelerator = "gpu" if cuda else "cpu"
    precision = "bf16-mixed" if cuda and torch.cuda.is_bf16_supported() else "32-true"
    batch_size = settings["batch_size"]
    per_pass = math.ceil(rows / batch_size)
    ceiling = recipe.get("max_steps")
    if ceiling is None:
        passes = recipe["passes"]
        # Regression without a Bins head (no predictive distribution for the entropy
        # stop) trains to its own pass count.
        if (
            task.task_type == TaskType.REGRESSION
            and recipe.get("regression_passes") is not None
        ):
            passes = recipe["regression_passes"]
            if type(passes) is not int or not 1 <= passes <= recipe["passes"]:
                raise ValueError(
                    "recipe regression_passes must be an integer in [1, passes], "
                    f"got {passes!r}."
                )
        steps = per_pass * passes
    else:
        if type(ceiling) is not int or ceiling < 1 or "passes" in recipe:
            raise ValueError(
                "recipe max_steps must be a positive integer replacing passes, "
                f"got {ceiling!r}."
            )
        steps = ceiling
    # Validate every half pass, bounded so large tables still check in well within an
    # hour.
    interval = min(max(per_pass // 2, 1), 2000)
    keep = policy.stop == "entropy" or (policy.stop is None and policy.average)
    if validate is not None:
        every, offsets = interval, (0,)
    else:
        every = per_pass
        offsets = tuple(
            sorted(
                {
                    round(j * per_pass / SNAPSHOTS_PER_PASS) % per_pass
                    for j in range(1, SNAPSHOTS_PER_PASS + 1)
                }
            )
        )
    if cuda and settings["workers"]:
        import resource

        # Loader workers hand each shared tensor storage over as a file descriptor;
        # packed batches of wide schemas exceed the common 1024-descriptor soft limit.
        soft, hard = resource.getrlimit(resource.RLIMIT_NOFILE)
        target = 1 << 20 if hard == resource.RLIM_INFINITY else hard
        if soft != resource.RLIM_INFINITY and soft < target:
            resource.setrlimit(resource.RLIMIT_NOFILE, (target, hard))
    micro = batch_size
    if cuda and settings.get("probe_batch"):
        micro = probe(
            schema_path,
            directory / "train.parquet",
            directory,
            batch_size,
            recipe,
            settings,
            history,
            seed,
            precision,
        )
    accumulate = batch_size // micro
    # Work left after training, for the time budget: preparing and reading out roughly
    # a validation period's worth of predictions, once per kept snapshot when a
    # prediction-time policy reads them all. Validation is inside the measured rate.
    predicted = max(int(stale.sum()), math.ceil(0.1 * len(train_table)))
    sweeps = max(1, steps * len(offsets) // every) if keep else 1
    margin = 0.0 if budget is None else max(120.0, 0.03 * budget)

    def after(rate: float) -> float:
        return predicted * sweeps / rate + predicted * prepare + margin

    threshold = recipe.get("gradient_clip_val", 0.25)
    if deadline is not None and time.monotonic() >= deadline:
        raise TimeoutError("relflow exhausted its fit budget before training began.")
    lit.seed_everything(seed, workers=True)
    ema = rf.EMA(decay=recipe["ema_decay"]) if recipe["ema_decay"] is not None else None
    snapshots = Snapshots(every, ema, offsets) if keep else None
    stopper = None if deadline is None else Deadline(deadline, batch_size, after)
    saver = Resume(every, directory / "resume.ckpt") if settings.get("resume") else None
    checkpoint = None
    while True:
        model = rf.Model.from_yaml(schema_path, batch_size=micro)
        # Holdout early stopping validates every `interval` optimizer steps (Lightning
        # counts micro-batches) and rolls back to the lowest validation loss at the end.
        validation = (
            dict(
                early_stopping=True,
                rollback=True,
                patience=policy.patience,
                checkpoint_dir=directory / "rollback",
                enable_checkpointing=True,
                val_check_interval=interval * accumulate,
                check_val_every_n_epoch=None,
            )
            if validate is not None
            else dict(
                early_stopping=False,
                rollback=False,
                enable_checkpointing=False,
                limit_val_batches=0,
            )
        )
        try:
            model.fit(
                loader(
                    model,
                    directory / "train.parquet",
                    seed,
                    settings,
                    predict=False,
                    history=history,
                    validate=validate,
                ),
                learning_rate=recipe["learning_rate"],
                weight_decay=recipe["weight_decay"],
                fused=cuda,
                callbacks=[
                    c for c in (ema, snapshots, stopper, saver) if c is not None
                ],
                **validation,
                max_epochs=-1,
                max_steps=steps,
                max_time=None
                if deadline is None
                else timedelta(seconds=max(deadline - time.monotonic(), 1.0)),
                accumulate_grad_batches=accumulate,
                ckpt_path=checkpoint,
                accelerator=accelerator,
                devices=1,
                precision=precision,
                gradient_clip_val=threshold,
                gradient_clip_algorithm="norm",
                deterministic=False,
                default_root_dir=str(directory),
                logger=False,
                enable_progress_bar=False,
                enable_model_summary=False,
                num_sanity_val_steps=0,
                log_every_n_steps=50,
            )
            break
        except torch.cuda.OutOfMemoryError:
            if saver is None or micro // 2 < MIN_BATCH:
                raise
        # Out of memory on an unlucky batch: halve the micro-batch, keep the effective
        # batch through accumulation, and resume from the last saved state.
        del model
        gc.collect()
        torch.cuda.empty_cache()
        micro //= 2
        accumulate *= 2
        checkpoint = saver.path if saver.path.exists() else None
        if snapshots is not None:
            snapshots.discard(saver.step if checkpoint is not None else 0)
        if checkpoint is None:
            saver.step = 0
    if model.trainer.global_step == 0:
        raise TimeoutError(
            "relflow exhausted its fit budget before the first optimizer step."
        )
    model.eval()
    return Fitted(
        model,
        structure,
        scratch,
        seed,
        accelerator,
        precision,
        batch_size,
        settings,
        history,
        policy,
        None if snapshots is None else snapshots.states,
    )


def sweep(
    fitted: Fitted, model: Any, states: list[dict[str, Any]], path: Path, rows: int
) -> list[np.ndarray]:
    """Read out every snapshot, then restore the model's current weights."""
    current = {
        k: v.detach().clone() if isinstance(v, torch.Tensor) else copy.deepcopy(v)
        for k, v in model.state_dict().items()
    }
    traced = []
    try:
        for state in states:
            model.load_state_dict(state, strict=False)
            traced.append(readout(fitted, model, path, rows))
    finally:
        model.load_state_dict(current)
    return traced


def predict(fitted: Fitted, task: EntityTask, db: Database, table: Table) -> np.ndarray:
    """Materialize the current provided DB and restore the exact anchor order."""
    if len(table) == 0:
        return np.empty(0, dtype=np.float64)
    directory = Path(fitted.directory.name)
    settings = fitted.execution
    context = Context.open(
        db,
        fitted.history.boundary
        if fitted.history is not None
        else task.dataset.val_timestamp,
        directory,
        threads=settings["duckdb_threads"],
        memory_limit=settings["duckdb_memory_limit"],
        max_temp_directory_size=settings["duckdb_spill_limit"],
    )
    try:
        if fitted.history is not None:
            context.freeze()
            fitted.history.prepare(context)
        path = materialize(
            context,
            fitted.structure,
            task,
            table,
            directory / "predict.parquet",
            labelled=False,
            history=fitted.history,
        )
    finally:
        context.close()
    from .hurdle import Bins

    policy = fitted.policy
    # Entropy stopping and averaging read out every kept snapshot. The rule needs a
    # predictive distribution: binary probabilities, or a regression Bins head.
    # Other regression heads keep their final weights at regression_passes.
    binary = task.task_type == TaskType.BINARY_CLASSIFICATION
    hurdle = None if fitted.history is None else fitted.history.hurdle
    binned = isinstance(hurdle, Bins)
    if fitted.snapshots and (
        (policy.stop == "entropy" and (binary or binned))
        or (policy.stop is None and policy.average)
    ):
        traced = sweep(fitted, fitted.model, fitted.snapshots, path, len(table))
        k = len(traced) - 1
        if policy.stop == "entropy":
            measured = entropies(traced)
            hits = [
                i
                for i, value in enumerate(measured)
                if value <= ENTROPY_RATIO * measured[0]
            ]
            k = hits[0] if hits else k
        window = traced[: k + 1] if policy.average else traced[k : k + 1]
        values = np.mean(window, axis=0)
    else:
        values = readout(fitted, fitted.model, path, len(table))
    if binned:
        values = hurdle.median(values)  # of the (averaged) distribution
    if not np.isfinite(values).all():
        raise RuntimeError("relflow predictions must be finite.")
    return values


def readout(fitted: Fitted, model: Any, path: Path, rows: int) -> np.ndarray:
    """One model's predictions in anchor order; a Bins head's per-row distribution."""
    from .hurdle import Bins

    output = model.predict(
        loader(model, path, fitted.seed, fitted.execution, predict=True),
        batch_size=fitted.execution.get("predict_batch", min(64, fitted.batch_size)),
        accelerator=fitted.accelerator,
        devices=1,
        precision=fitted.precision,
        logger=False,
        enable_progress_bar=False,
    )
    hurdle = None if fitted.history is None else fitted.history.hurdle
    if isinstance(hurdle, Bins):
        positions, values = hurdle.probabilities(output)
    elif hurdle is not None:
        decoded = hurdle.postprocessor(model).run(output)
        positions = decoded["inputs"].struct.field("__row_position").to_numpy()
        values = decoded["estimate"].to_numpy()
    else:
        result = output if isinstance(output, pa.Table) else output.to_arrow()
        positions = pc.struct_field(result["inputs"], "__row_position").to_numpy()
        content = pc.struct_field(
            pc.struct_field(result["predictions"], "target"), "content"
        )
        if pa.types.is_struct(content.type):
            content = pc.struct_field(content, "probability")
        values = content.to_numpy().astype(np.float64)
    if len(values) != rows or not np.array_equal(np.sort(positions), np.arange(rows)):
        raise RuntimeError("relflow must return exactly one prediction per anchor.")
    return values[np.argsort(positions)]
