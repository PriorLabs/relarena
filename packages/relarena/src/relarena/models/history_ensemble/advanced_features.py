"""Build additional training windows and relational graph features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import Database, EntityTask

from .augmented import commerce_windows, race_windows
from .features import make_features, training_rows
from .history import integers, seconds
from .networks import avito_extra, event_graph
from .race_ratings import ratings


def advanced_frame(
    ds: str,
    task: EntityTask,
    db: Database,
    train: pd.DataFrame,
    queries: pd.DataFrame,
    cutoff: pd.Timestamp,
    limits: np.ndarray | None = None,
) -> pd.DataFrame:
    """Add database-specific graph or driver ratings to a point-in-time frame."""
    X = make_features(ds, task, db, train, queries, cutoff, limits)
    dest = {}
    ids = integers(queries[task.entity_col])
    anchors = seconds(queries[task.time_col])
    ends = np.minimum(anchors, pd.Timestamp(cutoff).value // 10**9)
    if limits is not None:
        ends = np.minimum(ends, limits)
    tables = {k: v.df for k, v in db.table_dict.items()}
    extra = {"rel-event": event_graph, "rel-avito": avito_extra, "rel-f1": ratings}
    if ds == "rel-avito":
        dest.update({col: X[col].to_numpy() for col in X})
    extra[ds](tables, task, ids, ends, anchors, dest)
    dest = {k: v for k, v in dest.items() if k not in X}
    return pd.concat(
        [
            X,
            pd.DataFrame(
                {k: np.asarray(v, dtype="float32") for k, v in dest.items()}
            ).replace([np.inf, -np.inf], np.nan),
        ],
        axis=1,
    )


def advanced_train(
    ds: str,
    task: EntityTask,
    db: Database,
    train: pd.DataFrame,
    cutoff: pd.Timestamp,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Generate additional complete historical horizons and their feature matrix."""
    tables = {k: v.df for k, v in db.table_dict.items()}
    limits = None
    if ds in ("rel-event", "rel-avito"):
        rows = commerce_windows(ds, task, tables, train, cutoff)
        rows = training_rows(task, rows, seed, 480000)
    elif ds == "rel-f1":
        aug = race_windows(task, tables, train, cutoff)
        aug = aug[aug[task.time_col].dt.year >= 1970]
        rows = training_rows(task, aug, seed, 90000)
        # Randomize the frozen origin over historical January cutoffs independently of
        # the response.
        repeat = 2
        years = np.repeat(rows[task.time_col].dt.year.to_numpy(), repeat)
        rng = np.random.default_rng(seed)
        years = years - rng.choice(
            [0, 1, 2, 3, 4], len(years), p=[0.30, 0.24, 0.20, 0.16, 0.10]
        )
        rows = rows.iloc[np.repeat(np.arange(len(rows)), repeat)].reset_index(drop=True)
        limits = seconds(pd.to_datetime({"year": years, "month": 1, "day": 1}))
    else:
        raise KeyError(ds)
    X = advanced_frame(ds, task, db, train, rows, cutoff, limits)
    return X, rows[task.target_col].to_numpy(dtype=float)
