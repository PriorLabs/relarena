"""Serialize and tokenize label rows on the host's CPUs, in spawned worker pools.

`model.encode` runs `_serialize_chunk` in a pool initialized by
`_init_serialize_worker`, then `_pretokenize_file`, whose own pool tokenizes the
records into `<split>.tokens.u32`, `<split>.offsets.i64` and `<split>.meta.jsonl`
(what `model.Split` reads).
"""

from __future__ import annotations

import json
import multiprocessing
import os
import time
from collections.abc import Iterator
from datetime import datetime
from pathlib import Path
from typing import Any
from zoneinfo import ZoneInfo

import numpy as np

_WORKER_RECORDS: Any = None
_WORKER_TOKENIZER: Any = None
_PIT = False


def now_et() -> str:
    """The time in New York, as the logs show it."""
    return datetime.now(ZoneInfo("America/New_York")).strftime("%I:%M %p ET")


def _drop_table_columns(
    records: Any, drop_cols: set[str], drop_entity_cols: set[str] | None = None
) -> None:
    """Drop columns from non-entity (and optional entity) tables, keeping keys/time."""
    if not drop_cols and not drop_entity_cols:
        return
    entity_table = records.task["entity_table"]
    ent_set = drop_entity_cols or set()
    for tname, frame in list(records.db.items()):
        tmeta = records.meta[tname]
        keep_keys = {
            tmeta.get("pkey"),
            tmeta.get("time_col"),
            *tmeta.get("fkeys", {}),
        } - {None}
        target_set = ent_set if tname == entity_table else drop_cols
        to_drop = [c for c in frame.columns if c in target_set and c not in keep_keys]
        if to_drop:
            records.db[tname] = frame.drop(to_drop)


def _init_serialize_worker(
    db_root_str: str,
    task: str,
    rules: list[str],
    drop_cols: list[str],
    drop_entity_cols: list[str] | None = None,
    text_cap: int = 10**9,
    cell_cap: int = 120,
    edges: list[float] | None = None,
    records: Any = None,
) -> None:
    global _WORKER_RECORDS
    os.environ["POLARS_MAX_THREADS"] = "1"
    os.environ["RAYON_NUM_THREADS"] = "1"
    from relarena.models.kronecker import serialize

    serialize.EDGES = None if edges is None else np.asarray(edges, dtype=np.float64)

    serialize.TEXT = int(text_cap)
    serialize.CELL = int(cell_cap)
    serialize.RULES = set(rules)
    if records is None:
        records = serialize.Records(Path(db_root_str), task, ("train",))
        _drop_table_columns(records, set(drop_cols), set(drop_entity_cols or ()))
    _WORKER_RECORDS = records


def _serialize_chunk(rows: list[tuple[Any, str, Any]]) -> list[str]:
    from relarena.models.kronecker import serialize

    records = _WORKER_RECORDS
    out: list[str] = []
    for entity, when_iso, label in rows:
        when = datetime.fromisoformat(when_iso)
        built = records.record(entity, when)
        if serialize.EDGES is None:
            option_ids, answer = ["yes", "no"], 0 if label else 1
        elif not len(serialize.EDGES):
            # Regression with no bins: the prompt asks for the number itself.
            built["options"], option_ids, answer = [], [], 0
        else:
            option_ids = [f"bin{i}" for i in range(len(built["options"]))]
            answer = int(serialize.bin_of([label], serialize.EDGES)[0])
        rec: dict[str, Any] = {
            "id": f"{entity}@{when:%Y-%m-%d}",
            "prompt": built["prompt"],
            "criterion": built["criterion"],
            "options": built["options"],
            "option_ids": option_ids,
            "answer": answer,
        }
        if serialize.EDGES is not None and label is not None:
            rec["value"] = float(label)
        out.append(json.dumps(rec, ensure_ascii=False) + "\n")
    return out


def tokenizer(model: str, revision: str | None) -> Any:
    """Load the tokenizer at the backbone revision."""
    from transformers import AutoTokenizer

    from relarena.models.kronecker import pit_context

    if model == pit_context.MODEL:
        return pit_context.tokenizer(revision)
    return AutoTokenizer.from_pretrained(model, revision=revision)


def _init_tok_worker(model: str, revision: str | None) -> None:
    global _WORKER_TOKENIZER, _PIT
    from relarena.models.kronecker import pit_context

    os.environ["TOKENIZERS_PARALLELISM"] = "false"
    _PIT = model == pit_context.MODEL
    _WORKER_TOKENIZER = tokenizer(model, revision)


def _tokenize_chunk(lines: list[str]) -> tuple[bytes, list[int], list[str]]:
    from relarena.models.kronecker.prompt import token_ids as encode_record
    from relarena.models.kronecker.prompt import value_token_ids

    tok = _WORKER_TOKENIZER
    tok_parts: list[np.ndarray] = []
    lengths: list[int] = []
    meta_lines: list[str] = []
    for raw in lines:
        raw = raw.strip()
        if not raw:
            continue
        row = json.loads(raw)
        if _PIT:
            from relarena.models.kronecker.pit_context import encode_pit

            ids = encode_pit(tok, row)
        else:
            ids = (
                encode_record(tok, row) if row["options"] else value_token_ids(tok, row)
            )
        tok_parts.append(np.asarray(ids, dtype=np.uint32))
        lengths.append(len(ids))
        meta: dict[str, Any] = {
            "id": row["id"],
            "options": row["options"],
        }
        if "option_ids" in row:
            meta["option_ids"] = row["option_ids"]
        if "answer" in row:
            meta["answer"] = row["answer"]
        if "target" in row:
            meta["target"] = row["target"]
        if "value" in row:
            meta["value"] = row["value"]
        meta_lines.append(json.dumps(meta, ensure_ascii=False) + "\n")
    joined = np.concatenate(tok_parts).tobytes() if tok_parts else b""
    return joined, lengths, meta_lines


def _iter_chunks(seq: list[Any], chunk_size: int) -> Iterator[list[Any]]:
    for i in range(0, len(seq), chunk_size):
        yield seq[i : i + chunk_size]


def _iter_line_chunks(path: Path, chunk_size: int = 512) -> Iterator[list[str]]:
    buf: list[str] = []
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if not line.strip():
                continue
            buf.append(line)
            if len(buf) >= chunk_size:
                yield buf
                buf = []
    if buf:
        yield buf


def _pretokenize_file(
    jsonl_path: Path,
    out_dir: Path,
    split_name: str,
    model: str,
    revision: str | None,
    workers: int,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    tok_path = out_dir / f"{split_name}.tokens.u32"
    off_path = out_dir / f"{split_name}.offsets.i64"
    meta_path = out_dir / f"{split_name}.meta.jsonl"

    offsets: list[int] = [0]
    total_tokens = 0
    max_len = 0
    rows = 0

    from relarena.models.kronecker import prep as _pd

    ctx = multiprocessing.get_context("spawn")
    with (
        tok_path.open("wb") as tok_out,
        meta_path.open("w", encoding="utf-8") as meta_out,
        ctx.Pool(
            processes=workers,
            initializer=_pd._init_tok_worker,
            initargs=(model, revision),
        ) as pool,
    ):
        for tok_bytes, lengths, meta_lines in pool.imap(
            _pd._tokenize_chunk, _iter_line_chunks(jsonl_path, 512), chunksize=2
        ):
            if tok_bytes:
                tok_out.write(tok_bytes)
            for length in lengths:
                total_tokens += length
                offsets.append(total_tokens)
                max_len = max(max_len, length)
            rows += len(lengths)
            meta_out.writelines(meta_lines)

    np.asarray(offsets, dtype=np.int64).tofile(off_path)
    elapsed = time.perf_counter() - t0
    print(
        f"{now_et()} [pretok {split_name}] {rows:,} rows, {total_tokens:,} tok, "
        f"max={max_len:,} ({elapsed:.1f}s)",
        flush=True,
    )
    return {
        "rows": rows,
        "tokens": total_tokens,
        "max_length": max_len,
        "mean_length": round(total_tokens / max(rows, 1), 2),
        "seconds": round(elapsed, 2),
        "tokens_bytes": tok_path.stat().st_size,
        "offsets_bytes": off_path.stat().st_size,
        "meta_bytes": meta_path.stat().st_size,
    }
