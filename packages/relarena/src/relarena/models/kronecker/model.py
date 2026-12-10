"""`kronecker-2b`: Qwen3.5-2B LoRA decision models over relational text.

The models read each entity's relational history as text. `run` does everything
inside RelArena's timer: it writes the censored split databases out for the
serializer, serializes and tokenizes the rows on the host's CPUs, sizes the run by the
task's labelled rows (`plan`), picks a training length on the inner split (tasks under
500k labelled rows), refits on train ∪ val, and scores the masked test table. Every
task runs the same procedure with the same prompt settings (PROMPT); nothing is set
per task. Training is HF/PEFT on one GPU: the Kronecker decision model
(`decision.py`, flash-linear-attention kernels), LoRA rank 32 on every language-model
linear with the fused LoRA kernel, TF32 matmuls.

Everything the serializer knows of the task comes from the RelBench task RelArena
hands `run`: its columns and window, its class docstring (the question each prompt
opens with) and its class's `make_table` (the label, which the serializer computes at
past windows from the censored database's rows before each prediction time).

With STATE set (a directory), finished stages and 30-minute training checkpoints are
kept there, so an interrupted run resumes; TIMINGS records each stage's seconds.
"""

from __future__ import annotations

import hashlib
import json
import multiprocessing
import os
import sys
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
from relbench.base import Database, EntityTask, TaskType

from relarena_core.dataset import InnerSplit, OuterSplit
from relarena_core.registry import register_system
from relarena_core.system import RelArenaSystem

if TYPE_CHECKING:
    import pandas as pd
    import torch

MODEL, REVISION = "Qwen/Qwen3.5-2B", "15852e8c16360a2fea060d615a32b45270f8a8fc"
# Every task's prompts: every table and column, the serializer's rules (under
# "sparse", the zeros of a number column that is zero in most rows go unwritten) and
# every value whole. The largest class trains on a sample sized by tokens, so its text
# competes with its rows: there CAPS cut the entity's own values at `text_cap`
# characters (500, about the 128 tokens rt's text encoder reads) and any other row's at
# `cell_cap` (120).
PROMPT = dict(
    rules=[
        "question",
        "once",
        "ages",
        "windows",
        "past",
        "focus",
        "grandchildren",
        "sparse",
    ],
    text_cap=10**9,
    cell_cap=10**9,
)
CAPS = dict(text_cap=500, cell_cap=120)
# Every task's size class, by its labelled rows (train ∪ val): batch, rate, seeds, and
# the epochs `scan` each seed trains on the inner split while validation is scored
# CHECKS times (on at most VAL_ROWS rows), before every seed refits on train ∪ val for
# the length at the seed-mean validation-NLL minimum. The largest has no pick: one pass
# over a seeded sample sized (by a PILOT-row sample's mean) so that PREP_HOURS, the pass
# and test scoring take HOURS at the fixed rates TRAIN_RATE and SCORE_RATE (tokens per
# second on one RTX PRO 6000), so the size follows from the data alone.
CLASSES = [
    (10_000, dict(batch=32, rate=2e-5, seeds=8, scan=6)),
    (50_000, dict(batch=32, rate=2e-5, seeds=8, scan=2)),
    (500_000, dict(batch=64, rate=3e-5, seeds=1, scan=2)),
    (float("inf"), dict(batch=128, rate=4e-5, seeds=1, scan=None)),
]
CHECKS, VAL_ROWS, PILOT = 8, 8192, 4096
HOURS, PREP_HOURS, TRAIN_RATE, SCORE_RATE = 22, 0.75, 18_700, 38_000
SERIALIZE_WORKERS = 8
WARMUP, DECAY, TRAIN_TOKENS, SCORE_TOKENS = 0.05, 0.01, 8192, 65536
CHECKPOINT_SECONDS, LOG_EVERY = 1800, 50
STATE: Path | None = None
TIMINGS: dict = {}


def log(message: str) -> None:
    """Print `message`, stamped with the UTC time."""
    print(f"{time.strftime('%H:%M:%SZ', time.gmtime())} {message}", flush=True)


def timed(key: str, since: float) -> float:
    """Add the seconds since `since` to TIMINGS[key], and return the time now."""
    now = time.time()
    TIMINGS[key] = TIMINGS.get(key, 0.0) + now - since
    return now


def schedule(step: int, total: int, warmup: int) -> float:
    """Linear warmup, then linear decay to zero."""
    if step < warmup:
        return (step + 1) / warmup
    return max(0.0, (total - step) / max(1, total - warmup))


def plan(rows: int) -> dict:
    """The size class (CLASSES) of a task with `rows` labelled rows."""
    return next(dict(size) for limit, size in CLASSES if rows < limit)


def batches(count: int, batch: int, seed: int, total: int) -> list[np.ndarray]:
    """`total` updates of `batch` rows: a new seeded order each epoch."""
    out, epoch = [], 0
    while len(out) < total:
        order = np.random.default_rng((seed, epoch)).permutation(count)
        out += [order[start : start + batch] for start in range(0, count, batch)]
        epoch += 1
    return out[:total]


def microbatches(
    rows: Iterable[int], lengths: np.ndarray, tokens: int
) -> Iterator[list[int]]:
    """`rows` in batches of at most `tokens` padded tokens, longest first.

    Each batch is a power of two rows: fla compiles a kernel per batch size.
    """
    rows = sorted(rows, key=lambda i: -lengths[i])
    while rows:
        fit = min(len(rows), max(1, tokens // int(lengths[rows[0]])))
        size = 1 << (fit.bit_length() - 1)
        yield rows[:size]
        rows = rows[size:]


class Split:
    """Serialized, tokenized rows.

    Row i's ids are `tokens[offsets[i] : offsets[i + 1]]`.
    """

    def __init__(self, folder: Path, name: str) -> None:
        """Read the `name` split's tokens, offsets and meta rows from `folder`."""
        self.tokens = np.fromfile(folder / f"{name}.tokens.u32", dtype=np.uint32)
        self.offsets = np.fromfile(folder / f"{name}.offsets.i64", dtype=np.int64)
        self.lengths = np.diff(self.offsets)
        answers, self.option_ids = [], None
        with open(folder / f"{name}.meta.jsonl") as rows:
            for line in rows:
                row = json.loads(line)
                if self.option_ids is None:
                    self.option_ids = row["option_ids"]
                answers.append(row.get("answer", 0))
        self.answers = np.asarray(answers, dtype=np.int64)
        if len(self.answers) != len(self.lengths):
            raise ValueError(
                f"{name}: {len(self.answers)} meta rows for "
                f"{len(self.lengths)} token rows"
            )


def task_spec(task: EntityTask) -> dict:
    """What the serializer reads of the RelBench `task`.

    Its columns and window, its question (its class docstring) and the class whose
    `make_table` computes its label.
    """
    kind = type(task)
    return dict(
        entity_table=task.entity_table,
        entity_col=task.entity_col,
        time_col=task.time_col,
        target_col=task.target_col,
        timedelta=f"{task.timedelta.days} days",
        description=" ".join((kind.__doc__ or "").split()),
        label=f"{kind.__module__}.{kind.__qualname__}",
    )


def write_database(
    root: Path, db: Database, spec: dict, task_name: str, rows: pd.DataFrame
) -> None:
    """The censored `db`, and the rows to serialize, as the serializer reads them.

    Writes db/<table>.parquet, manifest.yaml and tasks/<task>/{manifest.yaml,
    train.parquet}. List cells become comma-joined text and timestamps microseconds.
    """
    import pandas as pd
    import polars as pl
    import yaml

    (root / "db").mkdir(parents=True, exist_ok=True)
    tables = {}
    for name, table in db.table_dict.items():
        frame = table.df.copy()
        for column in frame.columns:
            if frame[column].dtype == object:
                first = frame[column].dropna().head(1).tolist()
                if first and isinstance(first[0], (list, tuple, np.ndarray)):
                    frame[column] = frame[column].map(
                        lambda v: (
                            None
                            if v is None or (isinstance(v, float) and pd.isna(v))
                            else ", ".join(map(str, v))
                        )
                    )
        out = pl.from_pandas(frame)
        out = out.with_columns(
            pl.col(c).cast(pl.Datetime("us"))
            for c, t in out.schema.items()
            if isinstance(t, pl.Datetime)
        )
        out.write_parquet(root / "db" / f"{name}.parquet")
        tables[name] = {
            "pkey": table.pkey_col,
            "time_col": table.time_col,
            "fkeys": dict(table.fkey_col_to_pkey_table),
        }
    (root / "manifest.yaml").write_text(yaml.safe_dump({"tables": tables}))
    task_dir = root / "tasks" / task_name
    task_dir.mkdir(parents=True, exist_ok=True)
    (task_dir / "manifest.yaml").write_text(yaml.safe_dump(spec))
    labels = pl.from_pandas(rows)
    labels = labels.with_columns(
        pl.col(c).cast(pl.Datetime("us"))
        for c, t in labels.schema.items()
        if isinstance(t, pl.Datetime)
    )
    labels.write_parquet(task_dir / "train.parquet")


def encode(
    root: Path,
    task_name: str,
    spec: dict,
    rows: pd.DataFrame,
    prompt: dict,
    workers: int,
    name: str,
    out: Path,
) -> Split:
    """`rows` serialized against the database under `root`, and tokenized.

    `rows` (entity, time, target) are serialized with the `prompt` settings
    (PROMPT's keys, and the serializer's `drop`/`drop_entity` column lists); target
    is None on the masked test table.
    """
    from relarena.models.kronecker import prep

    targets = (
        rows[spec["target_col"]].tolist()
        if spec["target_col"] in rows
        else [None] * len(rows)
    )
    tuples = list(
        zip(
            rows[spec["entity_col"]].tolist(),
            [f"{t:%Y-%m-%d}" for t in rows[spec["time_col"]]],
            targets,
            strict=True,
        )
    )
    cached = f"{name}-{hashlib.sha256(json.dumps([prompt, tuples], sort_keys=True, default=str).encode()).hexdigest()[:12]}"  # noqa: E501
    # The same rows and prompt settings, from an earlier attempt: all three files, since
    # a run stopped while saving its state can leave the small ones without the tokens.
    if all(
        (out / f"{cached}{suffix}").exists()
        for suffix in (".tokens.u32", ".offsets.i64", ".meta.jsonl")
    ):
        return Split(out, cached)
    scratch = root / "encoded"
    scratch.mkdir(exist_ok=True)
    jsonl = scratch / f"{name}.jsonl"
    began = time.time()
    with (
        jsonl.open("w") as lines,
        multiprocessing.get_context("spawn").Pool(
            processes=min(SERIALIZE_WORKERS, max(1, workers // 2)),
            initializer=prep._init_serialize_worker,
            initargs=(
                str(root),
                task_name,
                prompt["rules"],
                prompt.get("drop", []),
                prompt.get("drop_entity", []),
                prompt.get("text_cap", 10**9),
                prompt["cell_cap"],
                None,
            ),
        ) as pool,
    ):
        count = 0
        for chunk in pool.imap(
            prep._serialize_chunk, prep._iter_chunks(tuples, 256), chunksize=2
        ):
            lines.writelines(chunk)
            count += len(chunk)
            if count % 50_000 < len(chunk):
                log(
                    f"serializing {name}: {count:,}/{len(tuples):,} "
                    f"({count / (time.time() - began):,.0f} rows/s)"
                )
    log(f"serialized {name}: {len(tuples):,} rows in {time.time() - began:,.0f}s")
    info = prep._pretokenize_file(jsonl, scratch, cached, MODEL, REVISION, workers)
    jsonl.unlink()
    # Whole files only, so a resumed run trusts them.
    for suffix in (".tokens.u32", ".offsets.i64", ".meta.jsonl"):
        os.replace(scratch / f"{cached}{suffix}", out / f"{cached}{suffix}")
    log(f"tokenized {name}: {info['tokens']:,} tokens, max {info['max_length']:,}")
    return Split(out, cached)


class Trainer:
    """One Qwen3.5-2B with a LoRA reset for each seed.

    Scores are the option letters' logits at the last token.
    """

    def __init__(self, letters: list[int]) -> None:
        """Load the model, with the fused LoRA forward and compiled MLPs and norms."""
        import torch
        from peft.tuners.lora import layer as lora_layer

        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        for limit in ("recompile_limit", "cache_size_limit"):
            if hasattr(torch._dynamo.config, limit):
                setattr(torch._dynamo.config, limit, 256)
        eager = lora_layer.Linear.forward

        def lora_add(
            result: torch.Tensor,
            x: torch.Tensor,
            a: torch.Tensor,
            b: torch.Tensor,
            scaling: float,
            p: float,
            training: bool,
        ) -> torch.Tensor:
            h = torch.nn.functional.dropout(x.to(a.dtype), p, training)
            delta = (
                torch.nn.functional.linear(torch.nn.functional.linear(h, a), b)
                * scaling
            )
            return (result + delta).to(result.dtype)

        fused = torch.compile(lora_add, dynamic=True)

        def forward(
            self: lora_layer.Linear, x: torch.Tensor, *args, **kwargs
        ) -> torch.Tensor:
            """PEFT's LoRA Linear forward for one plain adapter, compiled around it.

            Its casts, dropout, scaling and add are compiled around the two matmuls
            (1.19× a training step, same numerics).
            """
            names = [n for n in self.active_adapters if n in self.lora_A]
            if (
                args
                or kwargs
                or self.disable_adapters
                or self.merged
                or len(names) != 1
                or names[0] in self.lora_variant
                or self.lora_B[names[0]].bias is not None
                or not getattr(self, "cast_input_dtype_enabled", True)
            ):
                return eager(self, x, *args, **kwargs)
            dropout = self.lora_dropout[names[0]]
            p = dropout.p if isinstance(dropout, torch.nn.Dropout) else 0.0
            return fused(
                self.base_layer(x),
                x,
                self.lora_A[names[0]].weight,
                self.lora_B[names[0]].weight,
                float(self.scaling[names[0]]),
                float(p),
                self.training,
            )

        lora_layer.Linear.forward = forward
        from relarena.models.kronecker.decision import DecisionModel, Recipe

        self.torch = torch
        self.model = DecisionModel(Recipe(), "cuda")
        # Each decoder layer's MLP and norms compiled: 1.11–1.12× a training step on
        # hm and stack rows; the gated delta nets stay on fla's Triton kernels and
        # attention on SDPA.
        for layer in self.model.inner.language_model.layers:
            for part in ("mlp", "input_layernorm", "post_attention_layernorm"):
                getattr(layer, part).compile(dynamic=True)
        self.letters: list[int] = letters
        self.keys: dict[int, torch.Tensor] = {}
        self.padded: bool | None = None
        # No step waits on the GPU, so the host queues the next microbatch while the
        # GPU runs this one: copies are pinned and asynchronous, scores are read once
        # per pass, and transformers 5.26's two mask checks (does the batch pad?) read
        # `padded`, set from the host's row lengths, instead of the mask on the GPU.
        # Same masks, same numerics.
        import transformers.masking_utils as masking

        text = sys.modules[type(self.model.inner.language_model).__module__]
        ignore = masking._ignore_causal_mask_sdpa
        recurrent = text.create_recurrent_attention_mask

        def ignore_known(
            padding_mask: torch.Tensor | None,
            q_length: int,
            kv_length: int,
            q_offset: int | torch.Tensor,
            kv_offset: int,
            local_attention_size: int | None = None,
        ) -> bool:
            if (
                self.padded is None
                or local_attention_size is not None
                or isinstance(q_offset, torch.Tensor)
                or q_offset != 0
                or kv_length != q_length
            ):
                return ignore(
                    padding_mask,
                    q_length,
                    kv_length,
                    q_offset,
                    kv_offset,
                    local_attention_size,
                )
            return not self.padded

        def recurrent_known(
            config: object,
            inputs_embeds: torch.Tensor,
            attention_mask: torch.Tensor | None,
            cache: object = None,
            **kwargs: object,
        ) -> torch.Tensor | None:
            if (
                self.padded is None
                or attention_mask is None
                or attention_mask.ndim != 2
                or inputs_embeds.shape[1] == 1
            ):
                return recurrent(config, inputs_embeds, attention_mask, cache, **kwargs)
            if not self.padded:
                return None
            return attention_mask[:, -inputs_embeds.shape[1] :].contiguous()

        masking._ignore_causal_mask_sdpa = ignore_known
        text.create_recurrent_attention_mask = recurrent_known

    def gpu(self, array: np.ndarray) -> torch.Tensor:
        """`array` on the GPU, copied from pinned memory without waiting."""
        return self.torch.from_numpy(array).pin_memory().cuda(non_blocking=True)

    def logits(self, split: Split, batch: list[int]) -> torch.Tensor:
        """The option letters' logits at each row's last token, in float32."""
        torch = self.torch
        lengths = split.lengths[batch]
        length = int(lengths.max())
        ids = np.full((len(batch), length), self.model.pad_token, dtype=np.int64)
        mask = np.zeros((len(batch), length), dtype=np.int64)
        for j, i in enumerate(batch):
            ids[j, : split.lengths[i]] = split.tokens[
                split.offsets[i] : split.offsets[i + 1]
            ]
            mask[j, : split.lengths[i]] = 1
        ids, mask = self.gpu(ids), self.gpu(mask)
        self.padded = bool((lengths < length).any())
        try:
            hidden = self.model.inner(
                input_ids=ids, attention_mask=mask, use_cache=False
            ).last_hidden_state
        finally:
            self.padded = None
        last = hidden[torch.arange(len(batch), device="cuda"), mask.sum(1) - 1]
        options = len(split.option_ids)
        if options not in self.keys:
            self.keys[options] = torch.tensor(self.letters[:options], device="cuda")
        weight = self.model.model.get_output_embeddings().weight
        return last.float() @ weight[self.keys[options]].float().T

    def log_probs(self, split: Split, rows: Iterable[int] | None = None) -> np.ndarray:
        """Each row's log-probabilities over its options (zero for unscored rows)."""
        rows = range(len(split.answers)) if rows is None else rows
        out = np.zeros((len(split.answers), len(split.option_ids)))
        scored: list[int] = []
        parts = []
        self.model.model.eval()
        with self.torch.no_grad():
            for batch in microbatches(list(rows), split.lengths, SCORE_TOKENS):
                parts.append(self.torch.log_softmax(self.logits(split, batch), -1))
                scored += batch
        if parts:
            out[scored] = self.torch.cat(parts).cpu().numpy()
        self.model.model.train()
        return out

    def fit(
        self,
        key: str,
        split: Split,
        seed: int,
        total: int,
        config: dict,
        evaluate: Callable[[], float] | None = None,
        every: int = 0,
    ) -> dict:
        """Train `total` updates on `split`; `evaluate()` every `every` and at the end.

        Checkpoints to STATE/<key>.pt every CHECKPOINT_SECONDS and resumes from it.
        Returns the validation curve, {update: evaluate()}.
        """
        torch = self.torch
        self.model.reset(seed)
        params = [p for _, p in self.model.trainable()]
        optimizer = torch.optim.AdamW(
            params,
            lr=config["rate"],
            betas=(0.9, 0.999),
            eps=1e-8,
            weight_decay=DECAY,
        )
        order = batches(len(split.answers), config["batch"], seed, total)
        warmup = round(total * WARMUP)
        start, curve, read = 0, {}, 0
        saved = None if STATE is None else STATE / f"{key}.pt"
        if saved is not None and saved.exists():
            # On the host, AdamW's step counts stay there, as when not resumed.
            state = torch.load(saved, map_location="cpu")
            with torch.no_grad():
                for p, value in zip(params, state["lora"], strict=True):
                    p.copy_(value)
            optimizer.load_state_dict(state["optimizer"])
            start, curve = state["step"], state["curve"]
            log(f"{key}: resumed at update {start:,}")
        self.model.model.train()
        began, saved_at, losses = time.time(), time.time(), []
        for step in range(start, total):
            rows = order[step].tolist()
            for group in optimizer.param_groups:
                group["lr"] = config["rate"] * schedule(step, total, warmup)
            loss_sum = torch.zeros((), device="cuda")
            for batch in microbatches(rows, split.lengths, TRAIN_TOKENS):
                log_p = torch.log_softmax(self.logits(split, batch), -1)
                answer = self.gpu(split.answers[batch])
                loss = -log_p[
                    torch.arange(len(batch), device="cuda"), answer
                ].sum() / len(rows)
                loss.backward()
                loss_sum += loss.detach()
                read += int(split.lengths[batch].sum())
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            optimizer.step()
            optimizer.zero_grad(set_to_none=True)
            losses.append(loss_sum)
            done = step + 1
            if done % LOG_EVERY == 0 or done == total:
                rate = read / (time.time() - began)
                left = (total - done) * (time.time() - began) / (done - start) / 3600
                log(
                    f"{key}: update {done:,}/{total:,} "
                    f"loss {float(torch.stack(losses).mean()):.4f} "
                    f"{rate:,.0f} tok/s, {left:.2f} h left"
                )
                losses = []
            if evaluate is not None and (
                done == total or (every and done % every == 0)
            ):
                curve[done] = evaluate()
                log(f"{key}: validation NLL at {done:,}: {curve[done]:.5f}")
            if (
                saved is not None
                and time.time() - saved_at > CHECKPOINT_SECONDS
                and done < total
            ):
                torch.save(
                    {
                        "step": done,
                        "curve": curve,
                        "optimizer": optimizer.state_dict(),
                        "lora": [p.detach() for p in params],
                    },
                    saved.with_suffix(".tmp"),
                )
                os.replace(saved.with_suffix(".tmp"), saved)
                saved_at = time.time()
        TIMINGS.setdefault("train_tokens", 0)
        TIMINGS["train_tokens"] += read
        return curve


def done(key: str) -> dict | np.ndarray | None:
    """A finished stage's value as `keep` saved it, or None.

    The value is a pick curve (dict) or a seed's test margins (float array).
    """
    path = None if STATE is None else STATE / f"{key}.npy"
    if path is None or not path.exists():
        return None
    value = np.load(path, allow_pickle=True)
    return value.item() if value.ndim == 0 else value.astype(np.float64)


def keep(key: str, value: dict | np.ndarray) -> None:
    """Save a finished stage's value to STATE/<key>.npy, a whole file at a time."""
    if STATE is not None:
        with open(STATE / f"{key}.tmp", "wb") as out:
            np.save(out, np.asarray(value, dtype=object), allow_pickle=True)
        os.replace(STATE / f"{key}.tmp", STATE / f"{key}.npy")


@register_system
class Kronecker2B(RelArenaSystem):
    """Qwen3.5-2B LoRA decision models over each entity's history as text.

    `time_limit` is not read: the run's size comes from the task alone (`plan`), so a
    run is the same on any GPU and reproducible from its seed; its size classes keep
    it within RelArena's 24 h on one RTX PRO 6000.
    """

    name = "kronecker-2b"
    supported_task_types = frozenset({TaskType.BINARY_CLASSIFICATION})

    def run(
        self,
        task: EntityTask,
        *,
        inner_split: InnerSplit,
        outer_split: OuterSplit,
        seed: int,
        time_limit: float | None = None,
    ) -> np.ndarray:
        """Pick the training length on the inner split, refit, and score the test."""
        import pandas as pd

        task_name = self.run_identity.task
        spec = task_spec(task)
        workers = int(os.environ.get("RELARENA_CPUS") or len(os.sched_getaffinity(0)))
        work = Path(tempfile.mkdtemp(prefix="relarena-"))
        encoded = STATE or work
        columns = [spec["entity_col"], spec["time_col"], spec["target_col"]]
        since = time.time()

        rows = pd.concat(
            [outer_split.train_table.df[columns], outer_split.val_table.df[columns]],
            ignore_index=True,
        )
        size = plan(len(rows))
        TIMINGS["plan"] = size
        log(f"plan for {len(rows):,} labelled rows: {size}")
        seeds = [42 + 1000 * seed + i for i in range(size["seeds"])]
        prompt = {**PROMPT, **(CAPS if size["scan"] is None else {})}

        trainer, pick = None, None
        if size["scan"] is not None:
            inner_rows = inner_split.train_table.df[columns]
            val = inner_split.eval_table.df[columns]
            if len(val) > VAL_ROWS:
                val = val.sample(n=VAL_ROWS, random_state=seed)
            write_database(
                work / "inner", inner_split.db_state, spec, task_name, inner_rows
            )
            since = timed("write_s", since)
            train = encode(
                work / "inner",
                task_name,
                spec,
                inner_rows,
                prompt,
                workers,
                "inner-train",
                encoded,
            )
            check = encode(
                work / "inner",
                task_name,
                spec,
                val,
                prompt,
                workers,
                "inner-validation",
                encoded,
            )
            since = timed("encode_s", since)
            trainer = Trainer(self.letters())
            since = timed("load_s", since)
            per_epoch = -(-len(train.answers) // size["batch"])
            total = max(1, round(size["scan"] * per_epoch))
            curves = []
            for s in seeds:
                curve = done(f"pick-{s}")
                if curve is None:

                    def evaluate() -> float:
                        log_p = trainer.log_probs(check)
                        return float(
                            -log_p[np.arange(len(check.answers)), check.answers].mean()
                        )

                    curve = trainer.fit(
                        f"pick-{s}",
                        train,
                        s,
                        total,
                        size,
                        evaluate,
                        max(1, round(total / CHECKS)),
                    )
                    keep(f"pick-{s}", curve)
                curves.append(curve)
            steps = sorted(set.intersection(*(set(c) for c in curves)))
            mean = {step: float(np.mean([c[step] for c in curves])) for step in steps}
            best = min(mean, key=mean.get)
            pick = best / per_epoch
            TIMINGS["pick"] = {"curve": mean, "step": best, "epochs": pick}
            log(
                f"length pick: seed-mean validation NLL lowest at update {best:,} "
                f"= {pick:.3f} epochs"
            )
            since = timed("pick_s", since)

        write_database(work / "outer", outer_split.db_state, spec, task_name, rows)
        since = timed("write_s", since)
        test = encode(
            work / "outer",
            task_name,
            spec,
            outer_split.eval_table.df,
            prompt,
            workers,
            "outer-test",
            encoded,
        )
        if size["scan"] is None:
            order = np.random.default_rng(seed).permutation(len(rows))
            pilot = encode(
                work / "outer",
                task_name,
                spec,
                rows.iloc[order[:PILOT]],
                prompt,
                workers,
                "outer-pilot",
                encoded,
            )
            tokens = TRAIN_RATE * (
                3600 * (HOURS - PREP_HOURS) - test.lengths.sum() / SCORE_RATE
            )
            sample = int(tokens / pilot.lengths.mean()) // size["batch"] * size["batch"]
            log(
                f"sample: {sample:,} rows of {pilot.lengths.mean():,.0f} mean tokens, "
                f"{tokens / 1e9:.2f}B tokens"
            )
            if sample < len(rows):
                rows = rows.iloc[order[:sample]].sort_values(
                    [spec["time_col"], spec["entity_col"]]
                )
        train = encode(
            work / "outer",
            task_name,
            spec,
            rows.reset_index(drop=True),
            prompt,
            workers,
            "outer-train",
            encoded,
        )
        since = timed("encode_s", since)
        if trainer is None:
            trainer = Trainer(self.letters())
            since = timed("load_s", since)
        per_epoch = -(-len(train.answers) // size["batch"])
        total = max(1, round(pick * per_epoch)) if pick is not None else per_epoch
        TIMINGS.update(
            updates=total,
            train_rows=len(train.answers),
            test_rows=len(test.answers),
            test_tokens=int(test.lengths.sum()),
            seeds=seeds,
        )
        logits = []
        for s in seeds:
            margin = done(f"refit-{s}")
            if margin is None:
                trainer.fit(f"refit-{s}", train, s, total, size)
                since = timed("train_s", since)
                log_p = trainer.log_probs(test)
                margin = log_p[:, 0] - log_p[:, 1]
                since = timed("score_s", since)
                keep(f"refit-{s}", margin)
            logits.append(margin)
        # Equal-weight average of the seeds' logits; option 0 is "Yes", the positive
        # class.
        return 1 / (1 + np.exp(-np.mean(logits, axis=0)))

    @staticmethod
    def letters() -> list[int]:
        """The token ids of the option letters A-P in Qwen3.5-2B's tokenizer."""
        from transformers import AutoTokenizer

        from relarena.models.kronecker.prompt import letter_ids

        return letter_ids(AutoTokenizer.from_pretrained(MODEL, revision=REVISION))
