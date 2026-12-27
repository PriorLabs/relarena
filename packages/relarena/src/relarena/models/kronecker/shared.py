"""Read-only tables and row indexes shared by the local RelArena serializer pool."""

from __future__ import annotations

import multiprocessing
import os
import tempfile
from collections.abc import Iterable, Iterator, Mapping
from contextlib import contextmanager
from dataclasses import dataclass
from datetime import datetime
from itertools import count
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
import polars as pl

if TYPE_CHECKING:
    from multiprocessing.pool import Pool

    from relarena.models.kronecker.serialize import Records


def _read_table(path: Path) -> pl.DataFrame:
    return pl.read_ipc(path, memory_map=True, rechunk=False)


def _read_array(path: Path) -> np.ndarray:
    return np.load(path, mmap_mode="r", allow_pickle=False)


@dataclass
class _File:
    path: Path

    def __reduce__(self) -> tuple:
        return (_read_table if self.path.suffix == ".arrow" else _read_array), (
            self.path,
        )


@dataclass
class _Index(Mapping):
    ids: np.ndarray
    data: np.ndarray
    offsets: np.ndarray | None = None

    def __len__(self) -> int:
        return len(self.ids)

    def __iter__(self) -> Iterator:
        return iter(self.ids)

    def __getitem__(self, key: Any) -> Any:
        if key is None:
            raise KeyError(key)
        i = self.ids.searchsorted(key)
        if i == len(self.ids) or self.ids[i] != key:
            raise KeyError(key)
        if self.offsets is None:
            return self.data[i].item()
        return self.data[self.offsets[i] : self.offsets[i + 1]]


def _stage(
    records: Records, folder: Path, dates: Iterable[str], rules: list[str]
) -> None:
    """Replace the builder's data with file references before starting workers."""
    serial = count()

    def store(data: pl.DataFrame | np.ndarray) -> Any:
        path = folder / str(next(serial))
        if isinstance(data, pl.DataFrame):
            path = path.with_suffix(".arrow")
            data.write_ipc(
                path, compression="uncompressed", compat_level=pl.CompatLevel.newest()
            )
        else:
            if data.dtype.hasobject:
                return data
            path = path.with_suffix(".npy")
            np.save(path, data, allow_pickle=False)
        return _File(path)

    def index(mapping: dict) -> Mapping:
        if not mapping:
            return {}
        ids = np.asarray(list(mapping))
        if ids.dtype.hasobject:
            return mapping
        if isinstance(next(iter(mapping.values())), np.ndarray):
            # lookup() sorts keys and preserves table order within groups.
            lengths = np.fromiter(
                map(len, mapping.values()), dtype=np.int64, count=len(ids)
            )
            return _Index(
                store(ids),
                store(np.concatenate(list(mapping.values()))),
                store(np.r_[0, lengths.cumsum()]),
            )
        order = ids.argsort()
        return _Index(
            store(ids[order]), store(np.asarray(list(mapping.values()))[order])
        )

    for stamp in dict.fromkeys(dates):
        when = datetime.fromisoformat(stamp)
        config = records.decide(when)
        if "past" in rules:
            rows, back, labels = records.answers(when)
            if any(table in config["links"] for table, _ in records.pointing):
                records.latest_past[when] = index(records.latest_past_map(when))
            records.answered[when] = index(rows), store(back), store(labels)
    records.sql = records.labels = None
    records.db = {name: store(table) for name, table in records.db.items()}
    records.index = {key: index(rows) for key, rows in records.index.items()}
    records.position = {name: index(rows) for name, rows in records.position.items()}
    records.past = index(records.past)
    records.keys = {key: store(values) for key, values in records.keys.items()}
    records.times = {name: store(values) for name, values in records.times.items()}
    records.label_time = store(records.label_time)
    records.label_known = store(records.label_known)
    records.label = store(records.label)


def worker_count(requested: int) -> int:
    """Return the pool size for the requested CPU count."""
    return min(16, max(1, requested))


@contextmanager
def pool(
    root: Path, task_name: str, prompt: dict, tuples: list[tuple], workers: int
) -> Iterator[Pool]:
    """Stage read-only records in the parent and map them in each worker."""
    from relarena.models.kronecker import prep, serialize

    args = (
        str(root),
        task_name,
        prompt["rules"],
        prompt.get("drop", []),
        prompt.get("drop_entity", []),
        prompt.get("text_cap", 10**9),
        prompt["cell_cap"],
        prompt.get("edges"),
    )
    threads = {
        name: os.environ.get(name)
        for name in (
            "POLARS_MAX_THREADS",
            "RAYON_NUM_THREADS",
            "OMP_NUM_THREADS",
            "MKL_NUM_THREADS",
            "OPENBLAS_NUM_THREADS",
        )
    }
    settings = serialize.EDGES, serialize.TEXT, serialize.CELL, serialize.RULES
    previous = prep._WORKER_RECORDS
    try:
        with tempfile.TemporaryDirectory(dir=root) as folder:
            for name in threads:
                os.environ[name] = "1"
            prep._init_serialize_worker(*args)
            records, prep._WORKER_RECORDS = prep._WORKER_RECORDS, None
            _stage(
                records,
                Path(folder),
                (stamp for _, stamp, _ in tuples),
                prompt["rules"],
            )
            processes = min(worker_count(workers), max(1, (len(tuples) + 255) // 256))
            print(
                f"Serializing {len(tuples):,} rows with {processes} local workers",
                flush=True,
            )
            with multiprocessing.get_context("spawn").Pool(
                processes=processes,
                initializer=prep._init_serialize_worker,
                initargs=(*args, records),
            ) as writers:
                yield writers
    finally:
        prep._WORKER_RECORDS = previous
        serialize.EDGES, serialize.TEXT, serialize.CELL, serialize.RULES = settings
        for name, value in threads.items():
            if value is None:
                os.environ.pop(name, None)
            else:
                os.environ[name] = value
