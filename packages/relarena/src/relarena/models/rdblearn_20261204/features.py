"""HopKeeper matrix keys for RelArena's cache.

The matrix itself is built by ``rdblearn.feature_source.collector_features``
on the RDBLearn hopkeeper branch. This module only names the artifact and
loads it through ``CacheConfig``.
"""

from __future__ import annotations

from collections.abc import Callable

import pandas as pd
from relarena_core.cache import CacheConfig, cache_key
from relarena_core.featurization.cache import cached_frame
from relarena_core.fingerprints import database_checksum, table_checksum
from relarena_core.identity import RunIdentity
from relbench.base import Database, EntityTask, Table

#: Matches ``DFS_CACHE_MAX_DEPTH`` on the RDBLearn hopkeeper branch.
MAX_HOP = 4
#: Depth 4 first, so a truncated ``n_trials`` still runs the default hop.
#: The warmer writes one file per entry from a single max-hop compute.
HOPS = (4, 2, 3)
#: Matches that branch's default ``agg_primitives``, in order.
AGGREGATORS = ("max", "min", "mean", "std", "count", "mode")
_CACHE_VERSION = 1


def matrix_key(
    task: EntityTask,
    db: Database,
    anchors: Table,
    history: Table,
    depth: int,
    identity: RunIdentity | None,
) -> str:
    """Return the parquet key for one HopKeeper matrix.

    The history checksum includes past labels. The anchor checksum does not
    include the target column.
    """
    dataset = "direct" if identity is None else identity.dataset
    db_fingerprint = (
        None if identity is None else identity.dataset_fingerprint
    ) or f"{int(database_checksum(db)):016x}"
    task_name = (
        f"{task.entity_table}-{task.target_col}"
        if identity is None or not identity.task
        else identity.task
    )
    phase = "direct" if identity is None or identity.phase is None else identity.phase
    return str(
        cache_key(
            "hopkeeper",
            f"v{_CACHE_VERSION}",
            f"{dataset}@{db_fingerprint}",
            task_name,
            f"phase-{phase}",
            f"depth-{int(depth)}",
            f"max-hop-{MAX_HOP}",
            "nest-2",
            "aggs-" + ".".join(AGGREGATORS),
            "anchor-"
            + f"{int(table_checksum(_without_target(anchors, task.target_col))):016x}",
            f"history-{int(table_checksum(history)):016x}",
            "matrix.parquet",
        )
    )


def cached_matrix(
    cache: CacheConfig,
    key: str,
    compute: Callable[[], pd.DataFrame],
) -> pd.DataFrame:
    """Load or build one matrix through the caller's ``CacheConfig``."""
    return cached_frame(
        cache,
        lambda: key,
        compute,
        validate=_frame_has_rows,
    )


def _without_target(table: Table, target_col: str) -> Table:
    columns = [column for column in table.df.columns if column != target_col]
    return Table(
        df=table.df[columns],
        fkey_col_to_pkey_table=table.fkey_col_to_pkey_table,
        pkey_col=table.pkey_col,
        time_col=table.time_col,
    )


def _frame_has_rows(frame: pd.DataFrame) -> None:
    if not isinstance(frame, pd.DataFrame) or len(frame.index) == 0:
        raise ValueError("HopKeeper matrix is empty")
