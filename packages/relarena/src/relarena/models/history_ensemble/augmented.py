"""Additional labeled windows drawn only from a fit phase's censored database."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask

from .history import integers, numbers, seconds


def new_windows(
    task: EntityTask,
    rows: pd.DataFrame,
    cutoff: pd.Timestamp,
    step: int,
    start: pd.Timestamp,
) -> pd.DatetimeIndex:
    """Find eligible historical origins missing from the task table."""
    final = pd.Timestamp(cutoff) - task.timedelta
    d = pd.date_range(pd.Timestamp(start).ceil("D"), final, freq=f"{step}D")
    return d.difference(rows[task.time_col].unique())


def commerce_windows(
    ds: str,
    task: EntityTask,
    db: dict[str, pd.DataFrame],
    train: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Recreate completed user and ad forecast windows from recorded activity."""
    name = task.__class__.__name__
    key = task.entity_col
    if ds == "rel-avito":
        st = db["SearchStream"]
        se = db["SearchInfo"]
        v = db["VisitStream"]
        if "Visits" in name:
            time = seconds(v.ViewDate)
            who = integers(v.UserID)
            mark = integers(v.AdID)
        elif "Clicks" in name:
            # RelBench conditions on a search in the horizon, even with no clicked ad.
            time = seconds(se.SearchDate)
            who = integers(se.UserID)
            ix = integers(st.SearchID)
            marks = (numbers(st.IsClick) == 1) & (integers(st.AdID) >= 0) & (ix >= 0)
            mark = np.bincount(ix[marks], minlength=len(se))
        else:
            time = seconds(st.SearchDate)
            who = integers(st.AdID)
            mark = st.IsClick.fillna(0).to_numpy()
        start = pd.Timestamp(train[task.time_col].min()) - pd.Timedelta(days=1)
        dates = new_windows(task, train, cutoff, 1, start)
        h = int(task.timedelta.total_seconds())
        out = []
        for when in dates:
            t = when.value // 10**9
            keep = (time > t) & (time <= t + h) & (who >= 0)
            d = pd.DataFrame({"who": who[keep], "mark": mark[keep]})
            g = d.groupby("who", sort=False).mark
            if "Visits" in name:
                y = g.nunique().gt(1)
            elif "Clicks" in name:
                y = g.sum().gt(1)
            else:
                y = g.mean()
                y = y[y > 0]
            out.append(
                pd.DataFrame(
                    {key: y.index, task.target_col: y.to_numpy(), task.time_col: when}
                )
            )
    elif ds == "rel-event":
        a = db["event_attendees"]
        a = a[a.user_id.notna()]
        who = integers(a.user_id)
        time = seconds(a.start_time)
        yes = a.status.isin(["yes", "maybe"]).to_numpy()
        inv = a.status.eq("invited").to_numpy()
        dates = new_windows(task, train, cutoff, 1, train[task.time_col].min())
        h = int(task.timedelta.total_seconds())
        out = []
        for when in dates:
            t = when.value // 10**9
            keep = (time > t) & (time <= t + h)
            uid = who[keep]
            df = pd.DataFrame({"id": uid, "yes": yes[keep], "invited": inv[keep]})
            gr = df.groupby("id", sort=False)
            if "Repeat" in name:
                y = gr.yes.max()
                y = y[y.index.isin(who[(time > t - 2 * h) & (time <= t) & yes])]
            elif "Ignore" in name:
                y = gr.invited.sum().gt(2)
            else:
                y = gr.yes.sum()
            out.append(
                pd.DataFrame(
                    {key: y.index, task.target_col: y.to_numpy(), task.time_col: when}
                )
            )
    else:
        raise KeyError(ds)
    return pd.concat([train] + out, ignore_index=True)


def race_windows(
    task: EntityTask,
    db: dict[str, pd.DataFrame],
    train: pd.DataFrame,
    cutoff: pd.Timestamp,
) -> pd.DataFrame:
    """Construct historical driver targets from qualifying grids and race results."""
    r = db["results"]
    q = db["qualifying"]
    name = task.__class__.__name__
    dt = task.timedelta
    top = "Top3" in name
    if top:
        early = r[r.date < q.date.min()][["driverId", "date", "grid"]].rename(
            columns={"grid": "v"}
        )
        early = early[early.v > 0]
        races = pd.concat(
            [
                early,
                q[["driverId", "date", "position"]].rename(columns={"position": "v"}),
            ]
        )
        val = races.v.to_numpy() <= 3
    else:
        races = r
        val = (
            numbers(r.positionOrder)
            if "Position" in name
            else r.statusId.ne(1).to_numpy()
        )
    start = max(pd.Timestamp("1975-01-01"), pd.Timestamp(races.date.min()))
    dates = new_windows(task, train, cutoff, 10, start)
    t = seconds(races.date)
    who = integers(races.driverId)
    out = []
    for d in dates:
        origin = d.value // 10**9
        mask = (t > origin) & (t <= origin + dt.total_seconds()) & (who >= 0)
        if not mask.any():
            continue
        gp = pd.Series(val[mask]).groupby(who[mask])
        y = gp.mean() if "Position" in name else gp.max()
        out.append(
            pd.DataFrame(
                {
                    task.time_col: d,
                    task.entity_col: y.index,
                    task.target_col: y.to_numpy(),
                }
            )
        )
    return pd.concat([train] + out, ignore_index=True)
