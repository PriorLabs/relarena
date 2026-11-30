"""Native relflow fit/predict execution for fixed size-tier recipes.

The registered adapters load the neural backend when fitting or predicting.
The harness supplies the phase database, label tables and execution budget.
"""

from __future__ import annotations

import copy
import gc
import json
import math
import os
import re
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

from . import controls, derive, raw, targets
from .context import Context, infer, materialize

if TYPE_CHECKING:
    from lightning.pytorch.utilities.types import STEP_OUTPUT

    from .v4 import History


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


@dataclass(frozen=True)
class Policy:
    """How a fit decides where training ends and which weights it keeps.

    stop=None keeps the final weights, or with ``average`` the mean readout of every
    snapshot. "entropy" (binary tasks) stops at the first per-pass snapshot whose mean
    predictive entropy on the rows being predicted falls to ``ratio`` times the first
    snapshot's and reads out that snapshot, or with ``average`` the mean of snapshots
    1..k; it needs no labels, so it runs when predicting. "holdout" withholds recent
    anchors from training (``split``: see ``holdout``), validates on them every
    ``validate_every`` optimizer steps, stops after ``patience`` validations without a
    lower loss, and rolls back to the best validated weights.
    """

    stop: str | None = None
    ratio: float = 0.84
    average: bool = False
    holdout: float = 0.05
    patience: int = 8
    validate_every: int | None = None
    split: str = "entity"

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
        ratio = recipe.get("stop_ratio", 0.84)
        if (
            isinstance(ratio, bool)
            or not isinstance(ratio, (int, float))
            or not 0 < ratio < 1
        ):
            raise ValueError(f"recipe stop_ratio must lie in (0, 1), got {ratio!r}.")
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
        every = recipe.get("validate_every")
        if every is not None and (type(every) is not int or every < 1):
            raise ValueError(
                "recipe validate_every must be a positive integer or null, "
                f"got {every!r}."
            )
        split = recipe.get("holdout_split", "entity")
        if split not in ("entity", "time"):
            raise ValueError(
                f"recipe holdout_split must be 'entity' or 'time', got {split!r}."
            )
        return cls(
            stop,
            float(ratio),
            readout == "average",
            float(holdout),
            patience,
            every,
            split,
        )


# Held-out anchors validated: below the floor the loss is too noisy to stop by; above
# the cap, each validation costs more than it resolves. At most a quarter of anchors.
HOLDOUT_ROWS = (1000, 20_000)
# Snapshots a step-budgeted trace keeps: each costs a readout of every prediction row.
TRACE_CAP = 32
# Prediction rows a step-budgeted trace reads out per snapshot, in-process: each worker
# respawn and every extra row is paid once per snapshot. The final prediction uses all
# rows.
TRACE_ROWS = 8192
# Snapshots per pass in a pass-budgeted fit: a stopping rule can then land inside the
# first pass, where tasks that memorize fast peak.
SNAPSHOTS_PER_PASS = 2
# A probed micro-batch must leave this share of device memory free for the unlucky
# batch.
HEADROOM = 0.8
MIN_BATCH = 8


@dataclass
class Fitted:
    """Trained members, fixed structure, owned scratch directory, inference policy."""

    model: Any
    structure: raw.Task
    directory: Any
    seed: int
    accelerator: str
    precision: str
    batch_size: int
    execution: dict[str, Any]
    optimizer_measurements: dict[str, Any]
    history: History | None = None
    members: list[Any] | None = None
    policy: Policy | None = None
    # Per member: kept snapshots, their telemetry, and how the fit chose its weights.
    snapshots: list[list[dict[str, Any]]] | None = None
    telemetry: list[list[dict[str, Any]]] | None = None
    selection: list[dict[str, Any]] | None = None
    # Labels of the validated holdout rows in source order, for tracing holdout
    # predictions.
    holdout_labels: np.ndarray | None = None


class Snapshots(lit.Callback):
    """Keep the inference weights (EMA averages when present) at fixed optimizer steps.

    A snapshot is taken whenever the step modulo ``every`` is one of ``offsets``, so a
    pass of ``per_pass`` steps can hold several, each recorded with its fractional pass.
    With a constant LR, or a schedule horizon independent of where training stops, the
    snapshot at step s is the model a run stopping at s would produce, so one fit traces
    its whole stopping curve. Frozen parameters never change and are not copied, so load
    a snapshot with ``strict=False``. A run that stops between snapshots keeps its final
    weights as the last one. With ``cap``, a fit of unknown length keeps at most that
    many evenly spaced snapshots: past the cap, every other one is dropped and the
    spacing doubles.
    """

    def __init__(
        self,
        every: int,
        ema: Any | None,
        per_pass: int,
        offsets: tuple[int, ...] = (0,),
        cap: int | None = None,
    ):
        """Set the snapshot spacing, EMA source, steps per pass and optional cap."""
        self.every = every
        self.cap = cap
        self.offsets = offsets
        self.per_pass = per_pass
        self.ema = ema
        self.states: list[dict[str, Any]] = []
        # Signals a running fit can observe without labels, one record per snapshot, so
        # a stopping rule can later be fitted against the traced held-out scores.
        self.telemetry: list[dict[str, Any]] = []
        self.losses: list[float] = []
        self.frozen: set[str] = set()
        # Every validation's monitored loss, on the averaged weights early stopping
        # judges.
        self.validation: list[dict[str, float]] = []

    def on_validation_end(
        self, trainer: lit.Trainer, pl_module: lit.LightningModule
    ) -> None:
        """Record the monitored validation loss, skipping sanity checks."""
        loss = trainer.callback_metrics.get("loss/validate")
        if isinstance(loss, torch.Tensor) and not trainer.sanity_checking:
            self.validation.append(
                {
                    "step": int(trainer.global_step),
                    "pass": trainer.global_step / self.per_pass,
                    "loss": float(loss),
                }
            )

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
        """Log the batch loss and snapshot on scheduled steps, thinning past the cap."""
        loss = outputs.get("loss") if isinstance(outputs, dict) else outputs
        if isinstance(loss, torch.Tensor):
            self.losses.append(float(loss.detach()))
        if trainer.global_step % self.every in self.offsets:
            self.take(trainer, pl_module)
            if self.cap is not None and len(self.states) > self.cap:
                self.states, self.telemetry = self.states[1::2], self.telemetry[1::2]
                self.every *= 2

    def on_train_end(
        self, trainer: lit.Trainer, pl_module: lit.LightningModule
    ) -> None:
        """Keep the final weights unless their step already has a snapshot."""
        self.take(trainer, pl_module)

    def discard(self, step: int) -> None:
        """Drop snapshots after ``step``, which a resumed fit will train again."""
        kept = [i for i, record in enumerate(self.telemetry) if record["step"] <= step]
        self.states = [self.states[i] for i in kept]
        self.telemetry = [self.telemetry[i] for i in kept]
        self.losses = []

    @torch.no_grad()
    def take(self, trainer: lit.Trainer, pl_module: lit.LightningModule) -> None:
        """Record telemetry and a CPU copy of the non-frozen inference weights."""
        step = int(trainer.global_step)
        # Accumulated micro-batches share one optimizer step; keep one snapshot per
        # step.
        if step == 0 or (self.telemetry and self.telemetry[-1]["step"] == step):
            return
        record = {
            "snapshot": len(self.states) + 1,
            "step": step,
            "pass": step / self.per_pass,
            "train_loss": float(np.mean(self.losses)) if self.losses else None,
            "train_loss_last_tenth": float(
                np.mean(self.losses[-max(1, len(self.losses) // 10) :])
            )
            if self.losses
            else None,
            "lr": float(trainer.optimizers[0].param_groups[0]["lr"]),
            "metrics": {
                k: float(v)
                for k, v in trainer.callback_metrics.items()
                if isinstance(v, torch.Tensor)
                and v.numel() == 1
                and math.isfinite(float(v))
            },
        }
        self.losses = []
        state = {
            k: v.detach().to("cpu", copy=True)
            if isinstance(v, torch.Tensor)
            else copy.deepcopy(v)
            for k, v in pl_module.state_dict().items()
            if k not in self.frozen
        }
        if self.ema is not None:
            gap = norm = 0.0
            live = dict(pl_module.named_parameters())
            for name, value in self.ema.average.items():
                if name in state:
                    state[name] = value.detach().to("cpu", copy=True)
                if name in live:
                    gap += float((value - live[name].detach()).float().pow(2).sum())
                    norm += float(live[name].detach().float().pow(2).sum())
            record["ema_gap"] = (gap / norm) ** 0.5 if norm else None
        if self.states:
            previous = self.states[-1]
            change = scale = 0.0
            for name, value in state.items():
                if (
                    isinstance(value, torch.Tensor)
                    and value.is_floating_point()
                    and name in previous
                    and previous[name].shape == value.shape
                ):
                    change += float((value - previous[name]).float().pow(2).sum())
                    scale += float(previous[name].float().pow(2).sum())
            record["weight_change"] = (change / scale) ** 0.5 if scale else None
        self.states.append(state)
        self.telemetry.append(record)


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
        self.stopped = False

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
            self.stopped = True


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


def capabilities(config: dict[str, Any]) -> int:
    """Check the SDK features required by the selected schema and recipe."""
    version = targets.version(config)
    if version == 1:
        return version
    if version == 7 and not hasattr(rf, "Index"):
        raise RuntimeError(
            "Schema V7 requires a relflow SDK with Index, such as 0.6.0."
        )
    if version >= 4:
        head = "Enum" if version == 4 else "Number"
        if any(
            not hasattr(rf, name)
            for name in (head, "Duration", "preprocess", "postprocess")
        ):
            raise RuntimeError(
                f"relflow schema V{version} requires the relflow 0.5.2 SDK."
            )
    if version == 2 and "delta" not in getattr(
        getattr(rf, "Duration", None), "model_fields", {}
    ):
        raise RuntimeError(
            "relflow schema_version=2 requires an SDK with Duration(delta=True); "
            "use a duration-enabled SDK."
        )
    if not hasattr(rf, "Ordinal"):
        raise RuntimeError(
            f"relflow schema_version={version} requires an SDK with Ordinal."
        )
    if config.get("recipe", {}).get("ensemble") is not None:
        missing = [
            name
            for name, field in (
                ("Number", rf.Number),
                ("Boolean", rf.Boolean),
                ("Ordinal", rf.Ordinal),
            )
            if "ensemble" not in field.model_fields
        ]
        if missing:
            raise RuntimeError(
                f"relflow schema_version={version} requested ensemble heads, but the "
                f"SDK lacks ensemble on {', '.join(missing)}."
            )
    return version


def schema(
    structure: raw.Task,
    config: dict[str, Any],
    *,
    store: Path | None = None,
    history: History | None = None,
) -> dict[str, Any]:
    """Apply independent root, branch and target settings from the frozen recipe."""
    version = capabilities(config)
    if version == 2:
        from . import v2

        model = v2.model(
            structure,
            tier=config.get("tier") or derive.tier(config.get("training_rows")),
        )
    else:
        model = raw.model(structure)
    if version >= 4:
        if history is None or history.schema_version != version:
            raise ValueError(
                f"V{version} schema requires its own fitted outcome history."
            )
        model["fields"].update(history.fields(structure))
    recipe = config["recipe"]
    root_cross = recipe.get("root_cross", False)
    branch_cross = recipe.get("branch_cross", False)
    if type(root_cross) is not bool or type(branch_cross) is not bool:
        raise ValueError("root_cross and branch_cross must be booleans.")
    if (root_cross or branch_cross) and "cross" not in getattr(
        rf.Branch, "model_fields", {}
    ):
        raise RuntimeError("Field crossing requires a relflow SDK with Branch.cross.")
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
                if (
                    field["type"] in {"number", "ordinal", "boolean"}
                    and recipe.get("ensemble") is not None
                ):
                    field["ensemble"] = recipe["ensemble"]
            else:
                field["hide"] = recipe["mask"]
                if field["type"] == "text":
                    field["max_length"] = (
                        min(128, config.get("text_token_cap", 128))
                        if version >= 5
                        else config.get("text_token_cap", field["max_length"])
                    )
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
                            **(
                                {
                                    "cache_dir": config["encoder_cache"],
                                    "local_files_only": True,
                                }
                                if config.get("encoder_cache") is not None
                                else {}
                            ),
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
    if version == 7:
        from .v7 import add_index, position_events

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

        target = (
            history.hurdle.preprocessor()
            if isinstance(history.hurdle, Bins)
            else positive_target.partial(cuts=history.hurdle.cuts)
        )
        # Validation scores the same zero-state or binned target the model trains on.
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
    frame: Any, task: EntityTask, fraction: float, seed: int, split: str = "entity"
) -> tuple[np.ndarray, np.ndarray] | None:
    """Anchors withheld from training and those validated, about ``fraction`` of all.

    "entity": test anchors are later rows of entities seen in training, so held-out
    rows come from the most recent anchors, and every recent anchor of a drawn entity
    is held out with the others: no training row of that entity is later than one of
    its held-out rows. Other entities' contemporaneous anchors stay in training.

    "time": every anchor at the latest timestamps is withheld, whole timestamps until
    they reach the target, so no training row shares or follows a held-out time, as
    test anchors follow all of training. That may withhold more than ``fraction`` (up
    to half of the anchors); at most ``HOLDOUT_ROWS[1]`` of them, drawn at random, are
    validated.
    """
    target = min(max(round(fraction * len(frame)), HOLDOUT_ROWS[0]), HOLDOUT_ROWS[1])
    times = frame[task.time_col].to_numpy()
    if split == "time":
        stamps, counts = np.unique(times, return_counts=True)
        reach = int(np.searchsorted(np.cumsum(counts[::-1]), target))
        if reach >= len(stamps) - 1:
            return None
        held = times >= stamps[::-1][reach]
        if held.sum() > len(frame) // 2:
            return None
        checked = held
        if held.sum() > HOLDOUT_ROWS[1]:
            checked = np.zeros(len(frame), dtype=bool)
            checked[
                np.random.default_rng(seed).choice(
                    np.flatnonzero(held), HOLDOUT_ROWS[1], replace=False
                )
            ] = True
        return held, checked
    if target > len(frame) // 4:
        return None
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
    return (picked, picked) if picked.sum() >= target // 2 else None


def subset(path: Path, rows: np.ndarray, output: Path) -> None:
    """Write the rows at sorted positions ``rows`` as a renumbered trace source."""
    source = pq.read_table(path)
    picked = source.filter(
        pa.array(np.isin(source.column("__row_position").to_numpy(), rows))
    )
    order = np.argsort(picked.column("__row_position").to_numpy())
    picked = picked.take(order).set_column(
        picked.schema.get_field_index("__row_position"),
        "__row_position",
        pa.array(np.arange(len(rows), dtype=np.int64)),
    )
    pq.write_table(picked, output)


def entropies(readouts: list[np.ndarray]) -> list[float]:
    """Mean binary entropy of each snapshot's probabilities over the predicted rows."""
    values = []
    for probabilities in readouts:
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
    version = capabilities(config)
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
        if version >= 2:
            labels = pa.Array.from_pandas(frame[task.target_col])
            structure = replace(
                structure, target_kind=targets.kind(task.task_type, labels)
            )
        history = None
        if version >= 4:
            from .v4 import History

            history = History.fit(
                context,
                task,
                train_table,
                structure,
                phase,
                schema_version=version,
                ordinal_hurdle=config["recipe"].get("ordinal_hurdle", True),
                number_hurdle=config["recipe"].get("number_hurdle", True),
                bins=config["recipe"].get("bins"),
            )
            context.freeze()
            history.prepare(context)
        # Intentional recency bias: every source pass ends with validation-period
        # anchors. The bounded loader shuffle preserves this bias in the EMA.
        # Their histories stay frozen at the validation boundary.
        stale = (frame[task.time_col] >= cutoff).to_numpy()
        picked = (
            holdout(frame, task, policy.holdout, seed, policy.split)
            if policy.stop == "holdout"
            else None
        )
        if policy.stop == "holdout" and picked is None:
            raise ValueError(
                f"relflow {policy.split} holdout early stopping needs at least "
                f"{4 * HOLDOUT_ROWS[0]} training anchors spread over enough "
                f"entities or timestamps, got {len(frame)} anchors at "
                f"{frame[task.time_col].nunique()} timestamps; "
                "use passes without a holdout stop."
            )
        held, checked = (
            (np.zeros(len(frame), dtype=bool),) * 2 if picked is None else picked
        )
        parts, holdouts, labels = [], [], []
        for name, period in (("fresh", ~stale), ("stale", stale)):
            if name == "stale" and history is None:
                context.freeze()
            selected = frame.loc[period & ~held]
            if name == "fresh":
                selected = selected.sample(frac=1, random_state=seed)
            for kind, rows, sink in (
                ("train", selected, parts),
                ("holdout", frame.loc[period & checked], holdouts),
            ):
                if not len(rows):
                    continue
                if kind == "holdout":
                    labels.append(rows[task.target_col].to_numpy())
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
            held_out = concatenate(holdouts, validate)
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
    members = recipe.get("members", 1)
    if type(members) is not int or members < 1:
        raise ValueError(f"recipe members must be a positive integer, got {members!r}.")
    floor = 1.0 if recipe.get("lr_floor_ratio") is None else recipe["lr_floor_ratio"]
    per_pass = math.ceil(rows / batch_size)
    ceiling = recipe.get("max_steps")
    if ceiling is None:
        passes = recipe["passes"]
        # The entropy stop serves binary tasks; regression trains to its own pass count.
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
        schedule_passes = recipe.get("schedule_passes", recipe["passes"])
        if type(schedule_passes) is not int or schedule_passes < recipe["passes"]:
            raise ValueError(
                "schedule_passes must be an integer >= passes, "
                f"got {schedule_passes!r}."
            )
        horizon = per_pass * schedule_passes
    else:
        if type(ceiling) is not int or ceiling < 1 or "passes" in recipe:
            raise ValueError(
                "recipe max_steps must be a positive integer replacing passes, "
                f"got {ceiling!r}."
            )
        steps = horizon = ceiling
    # Validate and snapshot every half pass, bounded so large tables still check in well
    # within an hour; half-pass traces let stopping rules be replayed after the fact.
    interval = policy.validate_every or min(max(per_pass // 2, 1), 2000)
    trace = os.environ.get("RELFLOW_TRACE_PASSES") == "1"
    keep = trace or policy.stop == "entropy" or (policy.stop is None and policy.average)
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
    # Work left after the last member trains, for the time budget: preparing and
    # reading out roughly a validation period's worth of predictions, once per kept
    # snapshot when a prediction-time policy reads them all. Validation is inside the
    # measured rate.
    predicted = max(int(stale.sum()), math.ceil(0.1 * len(train_table)))
    sweeps = max(1, steps * len(offsets) // every) if keep and not trace else 1
    margin = 0.0 if budget is None else max(120.0, 0.03 * budget)

    def after(rate: float, last: bool) -> float:
        return (
            predicted * sweeps * members / rate + predicted * prepare + margin
            if last
            else 0.0
        )

    threshold = recipe.get("gradient_clip_val", 0.25)
    fitted = Fitted(
        None,
        structure,
        scratch,
        seed,
        accelerator,
        precision,
        batch_size,
        settings,
        {},
        history,
        [],
        policy,
        [] if keep else None,
        [] if keep else None,
        [],
        np.concatenate(labels).astype(np.float64) if labels else None,
    )
    observations, spent = [], 0.0
    # Members share the materialized inputs and differ only in their seed; member k
    # of base seed s trains exactly like a single-member fit with seed s + k.
    for member in range(members):
        began = time.monotonic()
        if deadline is not None and member and deadline - began < spent:
            # Another member would not finish; the members already trained make the
            # ensemble.
            break
        if deadline is not None and began >= deadline:
            raise TimeoutError(
                "relflow exhausted its fit budget before training began."
            )
        member_seed = seed + member
        lit.seed_everything(member_seed, workers=True)
        share = (
            None
            if deadline is None
            else time.monotonic() + (deadline - time.monotonic()) / (members - member)
        )
        measurement = controls.OptimizerMeasurements(
            horizon, recipe["learning_rate"], floor, threshold
        )
        ema = (
            rf.EMA(decay=recipe["ema_decay"])
            if recipe["ema_decay"] is not None
            else None
        )
        snapshots = (
            Snapshots(
                every,
                ema,
                per_pass,
                offsets,
                cap=TRACE_CAP if validate is not None else None,
            )
            if keep
            else None
        )
        stopper = (
            None
            if share is None
            else Deadline(share, batch_size, partial(after, last=member == members - 1))
        )
        saver = (
            Resume(every, directory / f"resume-{member}.ckpt")
            if settings.get("resume")
            else None
        )
        checkpoint = None
        while True:
            model = rf.Model.from_yaml(schema_path, batch_size=micro)
            # Holdout early stopping validates every `interval` optimizer steps
            # (Lightning counts micro-batches) and rolls back to the lowest validation
            # loss at the end.
            validation = (
                dict(
                    early_stopping=True,
                    rollback=True,
                    patience=policy.patience,
                    checkpoint_dir=directory / f"rollback-{member}",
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
                        member_seed,
                        settings,
                        predict=False,
                        history=history,
                        validate=validate,
                    ),
                    learning_rate=recipe["learning_rate"],
                    weight_decay=recipe["weight_decay"],
                    fused=cuda,
                    scheduler=controls.scheduler(horizon, floor),
                    callbacks=[
                        c
                        for c in (measurement, ema, snapshots, stopper, saver)
                        if c is not None
                    ],
                    **validation,
                    max_epochs=-1,
                    max_steps=steps,
                    max_time=None
                    if share is None
                    else timedelta(seconds=max(share - time.monotonic(), 1.0)),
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
            # Out of memory on an unlucky batch: halve the micro-batch, keep the
            # effective batch through accumulation, and resume from the last saved
            # state.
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
                measurement = controls.OptimizerMeasurements(
                    horizon, recipe["learning_rate"], floor, threshold
                )
        done = int(model.trainer.global_step)
        if done == 0:
            raise TimeoutError(
                "relflow exhausted its fit budget before the first optimizer step."
            )
        observation = measurement.result(done)
        observation.update(
            planned_steps=steps,
            truncated=done < steps,
            micro_batch=micro,
            accumulate_grad_batches=accumulate,
        )
        observations.append(observation)
        model.eval()
        selection = {
            "steps": done,
            "planned_steps": steps,
            "deadline": bool(stopper and stopper.stopped),
            "micro_batch": micro,
            "accumulate_grad_batches": accumulate,
            "seconds": time.monotonic() - began,
        }
        if validate is not None:
            from lightning.pytorch.callbacks import EarlyStopping, ModelCheckpoint

            early = next(
                c for c in model.trainer.callbacks if isinstance(c, EarlyStopping)
            )
            kept = next(
                c for c in model.trainer.callbacks if isinstance(c, ModelCheckpoint)
            )
            step = re.search(r"step-(\d+)", Path(kept.best_model_path).name)
            selection.update(
                rule="holdout",
                split=policy.split,
                rows=held_out,
                withheld=int(held.sum()),
                validate_every=interval,
                validation=snapshots.validation if snapshots is not None else None,
                best_loss=None
                if kept.best_model_score is None
                else float(kept.best_model_score),
                best_step=None if step is None else int(step.group(1)),
                stopped_early=early.wait_count >= early.patience,
            )
        fitted.members.append(model)
        fitted.selection.append(selection)
        if keep:
            fitted.snapshots.append(snapshots.states)
            fitted.telemetry.append(snapshots.telemetry)
        spent = time.monotonic() - began
    fitted.model = fitted.members[0]
    fitted.optimizer_measurements = observations[0]
    return fitted


def sweep(
    fitted: Fitted, model: Any, states: list[dict[str, Any]], path: Path, rows: int
) -> list[Any]:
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

    policy = fitted.policy or Policy()
    members = fitted.members or [fitted.model]
    # Entropy and averaging read out every snapshot; a trace exports the first member's.
    # Regression under an entropy policy keeps its final weights at regression_passes.
    binary = task.task_type == TaskType.BINARY_CLASSIFICATION
    sweeping = (policy.stop == "entropy" and binary) or (
        policy.stop is None and policy.average
    )
    readouts, traces, chosen = [], [], []
    sample = checked = held = None
    if policy.stop == "holdout" and fitted.snapshots and fitted.snapshots[0]:
        # Step-budgeted traces chart the test curve and the holdout curve the stop
        # judged, each on a fixed row sample read in-process, so stopping rules can be
        # replayed on holdout predictions and checked against test.
        sample = np.sort(
            np.random.default_rng(0).choice(
                len(table), min(len(table), TRACE_ROWS), replace=False
            )
        )
        subset(path, sample, directory / "trace.parquet")
        if fitted.holdout_labels is not None:
            count = len(fitted.holdout_labels)
            checked = np.sort(
                np.random.default_rng(0).choice(
                    count, min(count, TRACE_ROWS), replace=False
                )
            )
            subset(
                directory / "holdout.parquet",
                checked,
                directory / "holdout-trace.parquet",
            )
    for index, member in enumerate(members):
        states = fitted.snapshots[index] if fitted.snapshots else []
        if sample is not None:
            inline = replace(fitted, execution={**fitted.execution, "workers": 0})
            traced = (
                sweep(inline, member, states, directory / "trace.parquet", len(sample))
                if index == 0
                else None
            )
            if index == 0 and checked is not None:
                held = sweep(
                    inline,
                    member,
                    states,
                    directory / "holdout-trace.parquet",
                    len(checked),
                )
        else:
            traced = (
                sweep(fitted, member, states, path, len(table))
                if states and (sweeping or index == 0)
                else None
            )
        traces.append(traced)
        if traced is None or not sweeping:
            readouts.append(readout(fitted, member, path, len(table)))
            chosen.append(None)
            continue
        k, record = len(traced) - 1, {}
        if policy.stop == "entropy":
            measured = entropies([values for values, _ in traced])
            hits = [
                i
                for i, value in enumerate(measured)
                if value <= policy.ratio * measured[0]
            ]
            k = hits[0] if hits else k
            record = {"rule": "entropy", "ratio": policy.ratio, "entropy": measured}
        window = traced[: k + 1] if policy.average else traced[k : k + 1]
        readouts.append(
            (
                np.mean([values for values, _ in window], axis=0),
                None
                if window[0][1] is None
                else np.mean([p for _, p in window], axis=0),
            )
        )
        chosen.append(
            {
                **record,
                "snapshot": k + 1,
                "average": policy.average,
                "snapshots": len(traced),
            }
        )
    export = os.environ.get("RELFLOW_EXPORT_DIR")
    if fitted.history is not None and isinstance(fitted.history.hurdle, Bins):
        # Average the members' distributions, then read out the mixture median.
        probabilities = np.mean([r[1] for r in readouts], axis=0)
        values = fitted.history.hurdle.median(probabilities)
        if export:
            np.savez(
                Path(export) / "distribution.npz",
                probabilities=probabilities,
                members=np.stack([r[1] for r in readouts]),
                amounts=np.asarray(fitted.history.hurdle.amounts, dtype=np.float64),
            )
    else:
        stacked = np.stack([r[0] for r in readouts])
        # Probabilities average; point regressions take the member median.
        values = (
            stacked.mean(axis=0)
            if task.task_type == TaskType.BINARY_CLASSIFICATION
            else np.median(stacked, axis=0)
        )
        if export and len(readouts) > 1:
            np.save(Path(export) / "members.npy", stacked, allow_pickle=False)
    if not np.isfinite(values).all():
        raise RuntimeError("relflow predictions must be finite.")
    if export:
        if traces and traces[0]:
            np.save(
                Path(export) / "passes.npy",
                np.stack([v for v, _ in traces[0]]),
                allow_pickle=False,
            )
            if sample is not None:
                np.save(Path(export) / "trace_rows.npy", sample, allow_pickle=False)
            if held is not None:
                np.save(
                    Path(export) / "holdout_passes.npy",
                    np.stack([v for v, _ in held]),
                    allow_pickle=False,
                )
                np.save(
                    Path(export) / "holdout_labels.npy",
                    fitted.holdout_labels[checked],
                    allow_pickle=False,
                )
            (Path(export) / "telemetry.json").write_text(
                json.dumps(fitted.telemetry[0], allow_nan=True)
            )
        selection = [
            {**(fit or {}), **(pick or {})}
            for fit, pick in zip(fitted.selection or [{}] * len(members), chosen)
        ]
        (Path(export) / "selection.json").write_text(
            json.dumps(selection, allow_nan=True)
        )
    return values


def readout(
    fitted: Fitted, model: Any, path: Path, rows: int
) -> tuple[np.ndarray, np.ndarray | None]:
    """One member's predictions in anchor order, with its bin distribution if any."""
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
    probabilities = None
    if fitted.history is not None and isinstance(fitted.history.hurdle, Bins):
        positions, probabilities = fitted.history.hurdle.probabilities(output)
        values = fitted.history.hurdle.median(probabilities)
    elif fitted.history is not None and fitted.history.hurdle is not None:
        decoded = fitted.history.hurdle.postprocessor(model).run(output)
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
    order = np.argsort(positions)
    return values[order], None if probabilities is None else probabilities[order]
