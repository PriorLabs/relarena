"""Basket renewal, merchandise families, seasonality and conditional demand."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask

from .history import (
    DAY,
    HistoryView,
    Timeline,
    divide,
    integers,
    numbers,
    seconds,
    take,
)


def basket_history(
    df: pd.DataFrame,
    key: str,
    when: str,
    other: np.ndarray,
    amount: np.ndarray,
    channel: np.ndarray,
    ids: np.ndarray,
    ends: np.ndarray,
    horizon: int,
    dest: dict[str, np.ndarray],
) -> HistoryView:
    """Measure the size, frequency and intervals of past shopping occasions."""
    z = pd.DataFrame(
        {
            "who": integers(df[key]),
            "t": df[when].dt.floor("D").to_numpy(),
            "other": other,
            "amount": amount,
            "channel": channel,
        }
    )
    z = z[z.who >= 0]
    d = (
        z.groupby(["who", "t"], observed=True, sort=True)
        .agg(
            n=("other", "size"),
            unique=("other", "nunique"),
            price=("amount", "mean"),
            total=("amount", "sum"),
            channel=("channel", "mean"),
        )
        .reset_index()
    )
    dt = seconds(d.t)
    who = integers(d.who)
    same = np.r_[False, who[1:] == who[:-1]]
    gap = np.where(same, np.r_[np.nan, np.diff(dt) / DAY], np.nan)
    tl = Timeline(who, d.t)
    wins = (horizon, 3 * horizon, 8 * horizon, 0)
    v = tl.view(ids, ends, wins)
    v.features(
        dest,
        "basket",
        {
            "size": d.n,
            "unique": d.unique,
            "price": d.price,
            "total": d.total,
            "online": d.channel,
            "gap": gap,
            "loggap": np.log1p(gap),
            "short": np.where(np.isfinite(gap), gap <= horizon, np.nan),
        },
        last=(1, 2, 3, 5, 10, 20),
    )
    prior = v.lag(tl.time)
    a = (ends - prior) / DAY
    cg = gap[tl.order]
    for threshold in (0.15, 0.35, 0.65, 1, 1.4, 2, 4):
        days = max(1, round(horizon * threshold))
        counts = v.sums((cg <= days) & np.isfinite(cg))
        den = v.sums(np.isfinite(cg))
        for w in (3 * horizon, 0):
            dest[f"gapcdf_{days}_{w}"] = (counts[w] + 0.4) / (den[w] + 1.0)
    for lag in (1, 2, 3, 4):
        dest[f"gap_{lag}"] = v.lag(cg, lag)
        dest[f"basket_size_{lag}"] = v.lag(numbers(d.n)[tl.order], lag)
    dest["since_relative"] = a / (dest["basket_gap_m0"] + 0.5)
    for name in ("size", "total", "price", "online"):
        dest[f"basket_{name}_change"] = divide(
            dest[f"basket_{name}_last"] + 0.0001, dest[f"basket_{name}_m0"] + 0.0001
        )
    # Seasonal and weekly purchase habits, independently evaluated per query date.
    dow = d.t.dt.dayofweek.to_numpy()
    anchor_dow = (ends // DAY + 3) % 7
    for w in (3 * horizon, 0):
        sin = v.sums(np.sin(2 * np.pi * dow[tl.order] / 7))[w]
        cos = v.sums(np.cos(2 * np.pi * dow[tl.order] / 7))[w]
        dest[f"dow_strength{w}"] = divide(
            np.sqrt(sin**2 + cos**2), np.maximum(v.counts[w], 1)
        )
        dest[f"dow_alignment{w}"] = (
            sin * np.sin(2 * np.pi * anchor_dow / 7)
            + cos * np.cos(2 * np.pi * anchor_dow / 7)
        ) / np.maximum(v.counts[w], 1)
    return v


def seasonal_counts(
    tl: Timeline,
    ids: np.ndarray,
    ends: np.ndarray,
    horizon: int,
    dest: dict[str, np.ndarray],
) -> None:
    """Look up historical activity around the same point in prior years."""
    for yr in (1, 2):
        for shift in (-1, 0, 1):
            prev = tl.view(
                ids,
                ends - int(365.25 * yr - shift * horizon) * DAY,
                [horizon, 2 * horizon],
            )
            dest[f"season{yr}_{shift}"] = prev.counts[horizon]
            dest[f"seasonwide{yr}_{shift}"] = prev.counts[2 * horizon]


def labeled_groups(
    task: EntityTask,
    train: pd.DataFrame,
    ids: np.ndarray,
    ends: np.ndarray,
    groups: dict[str, pd.Series],
    dest: dict[str, np.ndarray],
    unit: np.ndarray | None = None,
) -> None:
    """Pool matured target values across related merchandise or customer groups."""
    key = integers(train[task.entity_col])
    matures = train[task.time_col] + task.timedelta
    y = numbers(train[task.target_col])
    h = task.timedelta.days
    for name, group in groups.items():
        codes, _ = pd.factorize(group, sort=False)
        historic = take(codes, key, -1).astype("int64")
        q = take(codes, ids, -1).astype("int64")
        tl = Timeline(historic, matures)
        vw = tl.view(q, ends, [h, 4 * h, 0])
        vals = (
            {"target": y}
            if unit is None
            else {
                "target": y,
                "units": np.log1p(y / np.maximum(take(unit, key), 0.001)),
            }
        )
        vw.features(dest, "similar_" + name, vals, last=(1,), span=False)


def retail_extra(
    ds: str,
    task: EntityTask,
    db: dict[str, pd.DataFrame],
    train: pd.DataFrame,
    ids: np.ndarray,
    ends: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Combine basket renewal, peer sales, prices and seasonal histories."""
    hm = ds == "rel-hm"
    tx = db["transactions" if hm else "review"]
    item = db["article" if hm else "product"]
    cust = db["customer"]
    k = "article_id" if hm else "product_id"
    u = "customer_id"
    when = "t_dat" if hm else "review_time"
    h = task.timedelta.days
    is_item = task.entity_table in ("product", "article")
    key = k if is_item else u
    other = u if is_item else k
    pid = integers(tx[k])
    who = integers(tx[key])
    counter = integers(tx[other])
    price = numbers(tx.price) if hm else take(numbers(item.price), pid)
    channel = numbers(tx.sales_channel_id) == 2 if hm else tx.verified.to_numpy(bool)
    tl = Timeline(who, tx[when])
    v = tl.view(ids, ends, [h, 4 * h, 0])
    basket_history(tx, key, when, counter, price, channel, ids, ends, h, dest)
    seasonal_counts(tl, ids, ends, h, dest)
    if is_item:
        if hm:
            groups = {
                k: item[k]
                for k in (
                    "product_code",
                    "prod_name",
                    "department_no",
                    "section_no",
                    "product_type_no",
                )
            }
            unit = None
        else:
            cat = item.category.map(
                lambda z: (
                    str(z[-1]) if isinstance(z, (list, np.ndarray)) and len(z) else None
                )
            )
            groups = {
                "brand": item.brand,
                "category": cat,
                "title": item.title.fillna("")
                .str.lower()
                .str.replace(r"\s*\([^)]*\)", "", regex=True)
                .str.slice(0, 40),
            }
            unit = numbers(item.price)
        labeled_groups(task, train, ids, ends, groups, dest, unit)
    elif hm:
        groups = {
            "zip": cust.postal_code,
            "age": pd.cut(cust.age, bins=np.arange(0, 111, 3)),
            "member": cust.club_member_status,
        }
        labeled_groups(task, train, ids, ends, groups, dest)
    else:
        name = cust.customer_name.fillna("").str.lower()
        groups = {
            "username": name.where(
                name.isin(
                    [
                        "amazon customer",
                        "kindle customer",
                        "amazoncustomer",
                        "a customer",
                        "customer",
                    ]
                ),
                "other",
            ),
            "name_length": name.str.len().clip(0, 40),
        }
        labeled_groups(task, train, ids, ends, groups, dest)
    # Popularity of the opposite endpoint at the time of each transaction, with
    # simultaneous events pooled symmetrically.
    if not is_item:
        other_tl = Timeline(pid, tx[when])
        r = other_tl.view(pid, seconds(tx[when]), [h, 4 * h, 0])
        rel_age = (r.ends - take(other_tl.time, r.first)) / DAY
        marks = {
            "popular": np.log1p(r.counts[h]),
            "trend": (r.counts[h] + 0.3) / (r.counts[4 * h] + 1),
            "age": np.log1p(np.maximum(rel_age, 0)),
        }
        if hm:
            # Price relative to that article's sales history; reduced prices identify
            # different baskets.
            hist = r.sums(price[other_tl.order])[4 * h] / np.maximum(r.counts[4 * h], 1)
            marks["discount"] = (price + 0.0001) / (hist + 0.0001)
        v.features(dest, "basket_items", marks, last=(1,), span=False)
    else:
        # Prior sales split by days of week, unique buyers and changes in customer mix.
        for j in (1, 2, 3, 4, 8):
            w = tl.view(ids, ends - j * h * DAY, [h])
            dest[f"hist_period_{j}"] = w.counts[h]
        t = seconds(tx[when])
        sort = np.lexsort((t, counter, who))
        first = np.r_[True, (np.diff(who[sort]) != 0) | (np.diff(counter[sort]) != 0)]
        new = np.zeros(len(who), dtype=bool)
        new[sort] = first
        vp = tl.view(ids, ends, [h, 4 * h, 0])
        vp.features(
            dest, "customers", {"new": new, "unit": price}, last=(1,), span=False
        )
