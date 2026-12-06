"""Historical driver and constructor ability, estimated from past race fields."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.sparse import coo_matrix, diags
from scipy.sparse.linalg import spsolve

from .history import DAY, integers, numbers, seconds


def ratings(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Estimate driver and constructor skill by regularized within-field regression."""
    r = db["results"]
    drivers = db["drivers"]
    n = len(drivers)
    teams = len(db["constructors"])
    ts = seconds(r.date)
    did = integers(r.driverId)
    tid = integers(r.constructorId)
    yr = r.date.dt.year.to_numpy(dtype=int)
    pos = numbers(r.positionOrder)
    grid = numbers(r.grid)
    count = numbers(r.groupby("raceId").positionOrder.transform("max")).clip(1)
    dnf = numbers(r.statusId) != 1
    grid = np.where(grid > 0, grid, count)
    order = np.argsort(ts, kind="stable")
    year0 = int(yr.min())
    g = (yr - year0) * teams + tid
    outcome = np.stack(
        [1 - (grid - 0.5) / count, 1 - (pos - 0.5) / count, ~dnf, grid <= 3], axis=1
    ).astype(float)
    for t in np.unique(ends):
        q = ends == t
        uid = ids[q]
        past = (ts <= t) & (did >= 0) & (tid >= 0) & (ts > t - DAY * 365.25 * 18)
        if not past.any():
            continue
        idx = order[past[order]]
        dd = did[idx]
        tt = tid[idx]
        age = (t - ts[idx]) / DAY / 365.25
        ranks = outcome[idx]
        sg, season = np.unique(g[idx], return_inverse=True)
        dim = n + teams + len(sg)
        rr = np.arange(len(idx))
        X = coo_matrix(
            (
                np.ones(3 * len(idx)),
                (np.tile(rr, 3), np.r_[dd, n + tt, n + teams + season]),
            ),
            shape=(len(idx), dim),
        ).tocsr()
        latest = np.full(n, -1, dtype=int)
        latest[dd] = np.arange(len(idx))
        mask = latest[uid] >= 0
        uid[mask]
        qi = np.maximum(latest[uid], 0)
        lastteam = tt[qi]
        lastseason = season[qi]
        for halflife in (1.5, 4.0, 10.0):
            weight = np.power(0.5, age / halflife)
            center = np.average(ranks, axis=0, weights=weight)
            wx = X.T.multiply(weight)
            prior = np.r_[np.full(n, 4.0), np.full(teams, 9.0), np.full(len(sg), 6.0)]
            coef = spsolve((wx @ X + diags(prior)).tocsc(), wx @ (ranks - center))
            for k, signal in enumerate(("grid", "finish", "survival", "top3")):
                for name, val in [
                    ("driver", coef[uid, k]),
                    ("team", coef[n + lastteam, k]),
                    ("car", coef[n + teams + lastseason, k]),
                ]:
                    out = dest.setdefault(
                        f"skill_{name}_{signal}_{halflife}",
                        np.full(len(ids), np.nan, dtype="float32"),
                    )
                    out[q] = np.where(mask, val, np.nan)
                pred = (
                    center[k]
                    + coef[uid, k]
                    + np.where(
                        mask,
                        0.75 * coef[n + lastteam, k]
                        + 0.5 * coef[n + teams + lastseason, k],
                        0,
                    )
                )
                dest.setdefault(
                    f"skill_total_{signal}_{halflife}",
                    np.full(len(ids), np.nan, dtype="float32"),
                )[q] = pred
        # Peak pace and consistency over seasons, using partially pooled rankings for
        # short seasons.
        z = pd.DataFrame(
            {
                "driver": dd,
                "year": yr[idx],
                "team": tt,
                "grid": ranks[:, 0],
                "finish": ranks[:, 1],
                "survival": ranks[:, 2],
                "top3": ranks[:, 3],
            }
        )
        ss = z.groupby(["driver", "year"]).agg(
            {
                "grid": ["mean", "count"],
                "finish": "mean",
                "survival": "mean",
                "top3": "mean",
            }
        )
        ss.columns = ["grid", "count", "finish", "survival", "top3"]
        ss = ss.reset_index()
        driver_year = (
            z.drop_duplicates(["driver", "year"])
            .groupby("driver")
            .year.agg(["max", "min", "count"])
            .reindex(np.arange(n))
        )
        for k in ("grid", "finish", "survival", "top3"):
            avg = ss[k].mean()
            ss[k] = (ss[k] * ss["count"] + 3 * avg) / (ss["count"] + 3)
            z2 = (
                ss.groupby("driver")[k]
                .agg(["max", "min", "last", "mean"])
                .reindex(np.arange(n))
            )
            for col in z2:
                dest.setdefault(
                    f"season_{k}_{col}", np.full(len(ids), np.nan, dtype="float32")
                )[q] = z2[col].to_numpy()[uid]
        for col in driver_year:
            dest.setdefault(
                "racing_years_" + col, np.full(len(ids), np.nan, dtype="float32")
            )[q] = driver_year[col].to_numpy()[uid]
        # Smooth observed race pace among drivers near one another in the recorded
        # identifier order.
        by = pd.Series(ranks[:, 0]).groupby(dd).mean()
        avail = by.index.to_numpy()
        ordered = by.to_numpy()
        for band in (2, 7, 30):
            all_ids = np.arange(n)
            dist = np.abs(all_ids[:, None] - avail[None, :])
            wt = np.exp(-dist / band)
            smooth = (wt @ ordered) / (wt.sum(axis=1) + 1e-10)
            dest.setdefault(
                "near_id_" + str(band), np.full(len(ids), np.nan, dtype="float32")
            )[q] = smooth[uid]
