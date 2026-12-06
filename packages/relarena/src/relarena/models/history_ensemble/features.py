"""Construct phase-specific feature frames and sample eligible fitting rows."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import Database, EntityTask

from .commerce import amazon, avito, hm
from .forum import stack
from .history import DAY, integers, label_features, seconds
from .sports import event, f1
from .trials import trial

FEATURES = {
    "rel-amazon": amazon,
    "rel-hm": hm,
    "rel-avito": avito,
    "rel-stack": stack,
    "rel-f1": f1,
    "rel-event": event,
    "rel-trial": trial,
}


def training_rows(
    task: EntityTask, df: pd.DataFrame, seed: int = 0, limit: int = 460000
) -> pd.DataFrame:
    """Sample from the entire eligible fit pool, with more weight on recent dates."""
    if len(df) <= limit:
        return df.reset_index(drop=True)
    # Eligible rows from the whole fit union remain in the sampling frame. Recent
    # periods get more weight.
    t = seconds(df[task.time_col])
    age = (t.max() - t) / DAY
    horizon = task.timedelta.days
    p = 0.25 + 0.75 * np.exp(-age / (horizon * 12))
    p = p / p.sum()
    take = np.random.default_rng(seed).choice(len(df), limit, replace=False, p=p)
    return df.iloc[np.sort(take)].reset_index(drop=True)


def make_features(
    dataset: str,
    task: EntityTask,
    db: Database,
    train: pd.DataFrame,
    queries: pd.DataFrame,
    cutoff: pd.Timestamp,
    history_limits: np.ndarray | None = None,
) -> pd.DataFrame:
    """Use each query's own entity, anchor, and the fitted database history."""
    anchors = seconds(queries[task.time_col])
    ids = integers(queries[task.entity_col])
    cutoff_seconds = pd.Timestamp(cutoff).value // 10**9
    ends = np.minimum(anchors, cutoff_seconds)
    if history_limits is not None:
        ends = np.minimum(ends, history_limits)
    db = {k: v.df for k, v in db.table_dict.items()}
    month = queries[task.time_col].dt.month.to_numpy()
    dest = {
        "season_sin": np.sin(month * np.pi / 6),
        "season_cos": np.cos(month * np.pi / 6),
        "year": queries[task.time_col].dt.year.to_numpy(),
        "entity_id": ids,
    }
    FEATURES[dataset](db, task, ids, ends, anchors, dest)
    delta = task.timedelta.days
    label_features(dest, task, train, ids, ends, (delta, 3 * delta, 6 * delta, 0))
    return pd.DataFrame(
        {k: np.asarray(v, dtype="float32") for k, v in dest.items()}
    ).replace([np.inf, -np.inf], np.nan)


def train_frame(
    dataset: str,
    task: EntityTask,
    db: Database,
    train: pd.DataFrame,
    cutoff: pd.Timestamp,
    seed: int,
) -> tuple[pd.DataFrame, np.ndarray]:
    """Create a labeled point-in-time matrix for the current training phase."""
    rows = training_rows(task, train, seed)
    limits = None
    if dataset == "rel-f1":
        # Simulate the long frozen evaluation period by forecasting several years from a
        # January snapshot.
        repeat = 5
        years = rows[task.time_col].dt.year.to_numpy()
        offsets = np.tile(np.arange(repeat), len(rows))
        years = np.repeat(years, repeat) - offsets
        rows = rows.iloc[np.repeat(np.arange(len(rows)), repeat)].reset_index(drop=True)
        limits = seconds(pd.to_datetime({"year": years, "month": 1, "day": 1}))
    X = make_features(dataset, task, db, train, rows, cutoff, limits)
    y = rows[task.target_col].to_numpy(dtype=float)
    return X, y
