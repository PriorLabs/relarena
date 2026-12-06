"""Point-in-time range aggregates. All indexing structures are fitted on history."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from relbench.base import EntityTask

DAY = 86400
STRIDE = 1 << 33
OFFSET = 2208988800  # seconds from 1900 to the Unix epoch


def seconds(times: ArrayLike) -> np.ndarray:
    """Convert datetimes to signed Unix seconds for temporal joins."""
    return np.asarray(times, dtype="datetime64[s]").astype("int64")


def integers(vals: ArrayLike) -> np.ndarray:
    """Convert nullable identifiers to integers with a missing sentinel."""
    if isinstance(vals, pd.Series):
        return vals.to_numpy(dtype=np.int64, na_value=-1)
    arr = np.asarray(vals)
    return (
        arr
        if arr.dtype == np.int64
        else pd.Series(arr).to_numpy(dtype=np.int64, na_value=-1)
    )


def numbers(vals: ArrayLike) -> np.ndarray:
    """Convert nullable numeric measurements to floating-point arrays."""
    if isinstance(vals, pd.Series):
        return vals.to_numpy(dtype=np.float64, na_value=np.nan)
    return np.asarray(vals, dtype=np.float64)


def take(values: ArrayLike, keys: np.ndarray, default: float = np.nan) -> np.ndarray:
    """Look up identifiers and assign a default to unavailable records."""
    values = np.asarray(values)
    good = (keys >= 0) & (keys < len(values))
    out = np.full(len(keys), default, dtype=float)
    out[good] = values[keys[good]]
    return out


def divide(a: ArrayLike, b: ArrayLike) -> np.ndarray:
    """Divide arrays while marking missing denominators."""
    return np.divide(
        a, b, out=np.full(np.broadcast(a, b).shape, np.nan), where=np.asarray(b) != 0
    )


class Timeline:
    """Store dated records in entity and timestamp order for historical lookups."""

    def __init__(self, keys: ArrayLike, times: ArrayLike) -> None:
        """Index records by entity and observation time."""
        ids = integers(keys)
        times = seconds(times)
        valid = (ids >= 0) & (times > -OFFSET) & (times < STRIDE - OFFSET)
        positions = np.flatnonzero(valid)
        combined = ids[valid] * STRIDE + (times[valid] + OFFSET)
        order = np.argsort(combined, kind="stable")
        self.order = positions[order]
        self.keys = combined[order]
        self.time = times[self.order]

    def view(
        self, ids: np.ndarray, ends: np.ndarray, windows: Sequence[int]
    ) -> HistoryView:
        """Locate the requested entity histories and their window boundaries."""
        return HistoryView(self, ids, ends, windows)


class HistoryView:
    """Represent the prefixes and time windows available to individual queries."""

    def __init__(
        self,
        timeline: Timeline,
        ids: np.ndarray,
        ends: np.ndarray,
        windows: Sequence[int],
    ) -> None:
        """Locate time-bounded windows within the sorted entity histories."""
        self.tl = timeline
        self.ids, self.ends = ids, ends
        lookup = ids * STRIDE + ends + OFFSET
        self.first = np.searchsorted(timeline.keys, ids * STRIDE)
        self.end = np.searchsorted(timeline.keys, lookup, side="right")
        self.lows = {
            w: self.first
            if w == 0
            else np.searchsorted(timeline.keys, lookup - w * DAY, side="right")
            for w in windows
        }
        self.counts = {w: self.end - lo for w, lo in self.lows.items()}

    def lag(self, values: np.ndarray, n: int = 1) -> np.ndarray:
        """Return the nth most recent observation for each query."""
        idx = self.end - n
        out = np.full(len(idx), np.nan)
        valid = idx >= self.first
        out[valid] = values[idx[valid]]
        return out

    def sums(self, sorted_values: np.ndarray) -> dict[str, np.ndarray]:
        """Compute window sums by differencing historical prefix sums."""
        prefix = np.empty(len(sorted_values) + 1)
        prefix[0] = 0
        np.cumsum(np.nan_to_num(sorted_values, nan=0), dtype="float64", out=prefix[1:])
        return {w: prefix[self.end] - prefix[lo] for w, lo in self.lows.items()}

    def features(
        self,
        dest: dict[str, np.ndarray],
        prefix: str,
        values: dict[str, ArrayLike] | None = None,
        last: Sequence[int] = (1, 3, 10),
        span: bool = True,
    ) -> HistoryView:
        """Compute historical means and last marks in the original table order."""
        for w, count in self.counts.items():
            dest[f"{prefix}_n{w}"] = count.astype("float32")
        tl = self.tl
        for k in last:
            dest[f"{prefix}_ago{k}"] = (
                (self.ends - self.lag(tl.time, k)) / DAY
            ).astype("float32")
        if span:
            has = self.end > self.first
            first = take(tl.time, self.first)
            dest[f"{prefix}_age"] = np.where(
                has, (self.ends - first) / DAY, np.nan
            ).astype("float32")
        if values:
            for name, val in values.items():
                x = numbers(val)[tl.order]
                sums = self.sums(x)
                counts = self.sums(np.isfinite(x)) if np.isnan(x).any() else self.counts
                for w in self.lows:
                    dest[f"{prefix}_{name}_m{w}"] = divide(sums[w], counts[w]).astype(
                        "float32"
                    )
                dest[f"{prefix}_{name}_last"] = self.lag(x).astype("float32")
        return self


def marks_per_day(tl: Timeline) -> np.ndarray:
    """Mark the first recorded action on each entity's active dates."""
    if not len(tl.keys):
        return np.empty(0, dtype=bool)
    return np.r_[
        True, (np.diff(tl.keys // STRIDE) != 0) | (np.diff(tl.time // DAY) != 0)
    ]


def activity(
    dest: dict[str, np.ndarray],
    name: str,
    tbl: pd.DataFrame,
    key: str,
    time: str,
    ids: np.ndarray,
    ends: np.ndarray,
    windows: Sequence[int],
    values: dict[str, ArrayLike] | None = None,
    last: Sequence[int] = (1, 3, 10),
    days: bool = False,
) -> HistoryView:
    """Aggregate history, recency and optionally the number of active dates."""
    tl = Timeline(tbl[key], tbl[time])
    view = tl.view(ids, ends, windows)
    view.features(dest, name, values, last)
    if days:
        for w, x in view.sums(marks_per_day(tl)).items():
            dest[f"{name}_days{w}"] = x.astype("float32")
    return view


def category(col: pd.Series) -> np.ndarray:
    # Fit the encoding on the censored database only. Hashing stays stable across
    # cutoffs.
    """Hash categorical values consistently across temporal cutoffs."""
    raw = col.astype("string")
    codes = pd.util.hash_pandas_object(raw, index=False).to_numpy() % 1048573
    return np.where(raw.isna(), np.nan, codes.astype("float64"))


def static(
    dest: dict[str, np.ndarray],
    tbl: pd.DataFrame,
    ids: np.ndarray,
    numeric: Sequence[str] = (),
    cats: Sequence[str] = (),
    texts: Sequence[str] = (),
) -> None:
    """Look up numerical, categorical and text-length attributes by entity."""
    for c in numeric:
        if c in tbl:
            dest[c] = take(numbers(tbl[c]), ids).astype("float32")
    for c in cats:
        if c in tbl:
            dest[f"cat_{c}"] = take(category(tbl[c]), ids).astype("float32")
    for c in texts:
        if c in tbl:
            dest[f"{c}_len"] = take(numbers(tbl[c].str.len()), ids).astype("float32")


def label_features(
    dest: dict[str, np.ndarray],
    task: EntityTask,
    train: pd.DataFrame,
    ids: np.ndarray,
    ends: np.ndarray,
    windows: Sequence[int],
) -> None:
    """Expose earlier targets only after their prediction horizons have elapsed."""
    df = train[[task.entity_col, task.time_col, task.target_col]].copy(deep=False)
    # A previous target becomes available only when its whole prediction window has
    # elapsed.
    tl = Timeline(df[task.entity_col], df[task.time_col] + task.timedelta)
    v = tl.view(ids, ends, windows)
    v.features(dest, "history", {"y": df[task.target_col]}, last=(1, 2, 4))
