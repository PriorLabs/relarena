"""Fill HopKeeper matrices for one RelBench task.

Run ``python -m relarena.models.rdblearn_20261204.warm_cache``. The matrices are the same
artifacts ``RDBLearnHopkeeperModel`` reads. This does not fit TabPFN.

Each anchor table is collected once at ``MAX_HOP``. The same frames are then
sliced to every hop in ``HOPS``, so the benchmark's per-hop cache keys all
hit and ``mode`` ties do not change between hops.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, NamedTuple

import pandas as pd
from relarena_core.cache import CacheConfig, resolve_cache_config
from relarena_core.dataset import TaskSource, concat_tables
from relarena_core.identity import RunIdentity
from relbench.base import Database, Table

from .features import HOPS, MAX_HOP, cached_matrix, matrix_key

_NEXT_TOKEN = 0


class _Labels(NamedTuple):
    frame: pd.DataFrame
    past: pd.DataFrame
    aggregators: tuple[str, ...]


def warm_hopkeeper_cache(source: TaskSource, cache: CacheConfig) -> None:
    """Fill every hop for the inner split and both outer histories."""
    if cache.directory is None or cache.on_miss != "fill":
        raise ValueError(
            "HopKeeper warming needs CacheConfig(directory, on_miss='fill')"
        )
    inner, outer = source.inner_split(), source.outer_split()
    full_outer_history = concat_tables(outer.train_table, outer.val_table)
    phases = (
        ("inner", inner.db_state, inner.train_table, inner.eval_table),
        ("outer", outer.db_state, outer.train_table, outer.eval_table),
        ("outer", outer.db_state, full_outer_history, outer.eval_table),
    )
    for phase, db, history, evaluation in phases:
        identity = source.run_identity(phase)
        for anchors in (history, evaluation):
            _cache_hops(cache, source, db, anchors, history, identity)


def _cache_hops(
    cache: CacheConfig,
    source: TaskSource,
    db: Database,
    anchors: Table,
    history: Table,
    identity: RunIdentity | None,
) -> None:
    """Write one parquet per hop from one collector pass."""
    global _NEXT_TOKEN
    prepared = _prepare(source, anchors, history)
    token = _NEXT_TOKEN
    _NEXT_TOKEN += 1
    for depth in HOPS:
        key = matrix_key(source.task, db, anchors, history, depth, identity)
        cached_matrix(
            cache,
            key,
            lambda depth=depth: _matrix_at_depth(source, db, prepared, depth, token),
        )


def _prepare(source: TaskSource, anchors: Table, history: Table) -> _Labels:
    """Label frames reused across the hop slices for one anchor table."""
    from rdblearn.constants import RDBLEARN_DEFAULT_CONFIG
    from rdblearn.relbench_v1 import label_frame

    task = source.task
    return _Labels(
        frame=label_frame(anchors.df, task.entity_col),
        past=label_frame(history.df, task.entity_col),
        aggregators=tuple(RDBLEARN_DEFAULT_CONFIG["dfs"]["agg_primitives"]),
    )


def _matrix_at_depth(
    source: TaskSource,
    db: Database,
    prepared: _Labels,
    depth: int,
    token: Any,
) -> pd.DataFrame:
    """Slice the shared max-hop matrix to ``depth``.

    ``token`` keeps the anchor and history frames stable, so HopKeeper computes
    the deep matrix on the first hop and slices it afterwards.
    """
    from rdblearn.feature_source import collector_features

    return collector_features(
        source.task,
        db,
        prepared.frame,
        depth=int(depth),
        max_hop=MAX_HOP,
        history=prepared.past,
        aggregators=prepared.aggregators,
        train_key=token,
    )


def main(argv: list[str] | None = None) -> int:
    """Warm one native RelBench task into a local cache directory."""
    from relarena.dataset import RelBenchDatasetTask

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset", required=True)
    parser.add_argument("--task", required=True)
    parser.add_argument("--cache-dir", type=Path, required=True)
    parser.add_argument("--no-download", action="store_true")
    args = parser.parse_args(argv)
    source = RelBenchDatasetTask(args.dataset, args.task, download=not args.no_download)
    warm_hopkeeper_cache(source, resolve_cache_config(args.cache_dir, on_miss="fill"))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
