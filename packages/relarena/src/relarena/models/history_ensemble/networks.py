"""Neighborhood activity and lagged response rates computed on observed events."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.sparse import coo_matrix, csr_matrix

from .history import DAY, Timeline, integers, numbers, seconds, take


def event_graph(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Propagate historical attendance and invitation rates over observed edges."""
    n = len(db["users"])
    social = db["user_friends"][["user", "friend"]].dropna()
    u = integers(social.user)
    v = integers(social.friend)
    friends = coo_matrix(
        (np.ones(len(u), dtype="float32"), (u, v)), shape=(n, n)
    ).tocsr()
    friends = (friends + friends.T).sign()
    friends.setdiag(0)
    friends.eliminate_zeros()
    ev = db["events"]
    all_a = db["event_attendees"]
    a = all_a[all_a.user_id.notna()]
    user = integers(a.user_id)
    event = integers(a.event)
    tm = seconds(a.start_time)
    stat = a.status.to_numpy()
    yes = (stat == "yes") | (stat == "maybe")
    inv = stat == "invited"
    # Event demographics are summarized solely from past events that the user actually
    # interacted with.
    agg = all_a.groupby(["event", "status"], observed=True).size().unstack(fill_value=0)
    size = agg.sum(axis=1)
    agg = agg.div(size.clip(lower=1), axis=0)
    agg["size"] = np.log1p(size)
    info = agg.reindex(event)
    rv = Timeline(user, a.start_time).view(ids, ends, [7, 28, 0])
    rv.features(dest, "community_events", {s: info[s] for s in agg.columns}, last=(1,))
    evcity, _ = pd.factorize(ev.city)
    groups = take(evcity, event, -1).astype("int64")
    known = event >= 0
    ecodes, _ = pd.factorize(event)
    valid = known & (ecodes >= 0)
    ne = int(ecodes.max() + 1)
    fd = np.asarray(friends.sum(axis=1)).ravel()
    dest["friend_known"] = take(fd, ids)

    def produce(
        graph: csr_matrix,
        label: str,
        stats: dict[str, np.ndarray],
        sel: np.ndarray,
        query_ids: np.ndarray,
    ) -> None:
        deg = np.asarray(graph.sum(axis=1)).ravel()
        den = np.maximum(deg, 1e-8)
        for k in stats:
            out = np.asarray(graph @ stats[k]) / den
            dest.setdefault(
                label + "_" + k, np.full(len(ids), np.nan, dtype="float32")
            )[sel] = take(out, query_ids)
        dest.setdefault(label + "_degree", np.zeros(len(ids), dtype="float32"))[sel] = (
            take(deg, query_ids)
        )

    for t in np.unique(ends):
        sel = ends == t
        qid = ids[sel]
        before = tm <= t
        stats = {}
        for w in (7, 28, 1000):
            m = before & (tm > t - w * DAY)
            count = np.bincount(user[m], minlength=n)
            attend = np.bincount(user[m & yes], minlength=n)
            invited = np.bincount(user[m & inv], minlength=n)
            stats[f"freq{w}"] = np.log1p(count)
            stats[f"yesrate{w}"] = (attend + 0.35) / (count + 1.5)
            stats[f"invfreq{w}"] = np.log1p(invited)
            stats[f"ignore{w}"] = (invited > 2).astype(float)
            stats[f"yes{w}"] = (attend > 0).astype(float)
        produce(friends, "friends", stats, sel, qid)
        m = before & valid
        by_event = coo_matrix(
            (np.ones(m.sum(), dtype="float32"), (user[m], ecodes[m])), shape=(n, ne)
        ).tocsr()
        weight = np.asarray(by_event.sum(axis=0)).ravel()
        weights = 1 / np.maximum(weight, 1)
        peers = (by_event.multiply(weights) @ by_event.T).tocsr()
        peers.setdiag(0)
        peers.eliminate_zeros()
        produce(peers, "coattend", stats, sel, qid)
        m = before & (groups >= 0)
        city = coo_matrix(
            (np.ones(m.sum(), dtype="float32"), (user[m], groups[m])),
            shape=(n, int(evcity.max()) + 1),
        ).tocsr()
        cnt = np.asarray(city.sum(axis=0)).ravel()
        sz = np.asarray(city.sum(axis=1)).ravel()
        for k in ("freq7", "invfreq7", "yesrate28", "ignore7"):
            group_prior = np.asarray(city.T @ stats[k]) / np.maximum(cnt, 1)
            out = np.asarray(city @ group_prior) / np.maximum(sz, 1)
            dest.setdefault("city_" + k, np.zeros(len(ids), dtype="float32"))[sel] = (
                take(out, qid)
            )


def avito_extra(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Calculate exposure rates and multi-hop search and visit histories."""
    se = db["SearchInfo"]
    st = db["SearchStream"]
    v = db["VisitStream"]
    w = (2, 4, 8, 0)
    key = task.entity_col
    # Exposure denominators and empirical-Bayes rates remain stable when the history
    # window length changes.
    for name in ["clicked", "visits", "phone", "search", "stream", "shows"]:
        if name + "_n0" not in dest:
            continue
        base_start = {
            "clicked": st.SearchDate,
            "stream": st.SearchDate,
            "shows": st.SearchDate,
            "visits": v.ViewDate,
            "search": se.SearchDate,
            "phone": db["PhoneRequestsStream"].PhoneRequestDate,
        }[name].min()
        obs = np.maximum((ends - pd.Timestamp(base_start).value / 1e9) / DAY, 0.25)
        for span in (2, 4, 7, 0):
            cnt = dest[f"{name}_n{span}"]
            days = obs if span == 0 else np.minimum(obs, span)
            dest[f"{name}_rate{span}"] = (cnt + 0.15) / (days + 0.5)
    if key == "AdID":
        for j in (2, 4, 7, 0):
            count = dest[f"shows_n{j}"]
            rate = dest[f"shows_click_m{j}"]
            ctr = np.nan_to_num(dest[f"shows_ctr_m{j}"], nan=0.005)
            dest[f"ctr_shrink{j}"] = (np.nan_to_num(rate) * count + ctr * 40) / (
                count + 40
            )
            dest[f"cond_ctr{j}"] = np.maximum(
                dest[f"ctr_shrink{j}"], 1 / (1 + dest[f"shows_rate{j}"] * 4)
            )
        return
    for j in (1, 2, 4, 7, 0):
        clicked = dest[f"clicked_n{j}"]
        n = dest[f"search_n{j}"]
        shows = dest[f"stream_n{j}"]
        views = dest[f"visits_n{j}"]
        for den, vv in [("search", n), ("show", shows), ("visit", views)]:
            dest[f"click_per_{den}{j}"] = (clicked + 0.4) / (vv + 10)
        dest[f"views_per_search{j}"] = (views + 1) / (n + 1)
        dest[f"shows_per_search{j}"] = (shows + 1) / (n + 1)
        dest[f"visit_diverse{j}"] = (dest[f"visit_newad{j}"] + 1) / (views + 1)
    idx = integers(st.SearchID)
    user = take(integers(se.UserID), idx, -1).astype("int64")
    click = numbers(st.IsClick)
    ctr = numbers(st.HistCTR)
    target = st.ObjectType.to_numpy() == 3
    tab = Timeline(user[target], st.SearchDate[target])
    vw = tab.view(ids, ends, w)
    vw.features(
        dest,
        "context",
        {
            "ctr": ctr[target],
            "pos": numbers(st.Position)[target],
            "click": click[target],
        },
        last=(1, 3),
    )
    # User's distribution of ad categories, impression ranks and click behavior per
    # search.
    ok = (idx >= 0) & (user >= 0)
    by = (
        pd.DataFrame(
            {
                "idx": idx[ok],
                "impressions": target[ok],
                "click": click[ok] == 1,
                "ctr": np.nan_to_num(ctr[ok]),
            }
        )
        .groupby("idx")
        .agg(
            impressions=("impressions", "sum"),
            click=("click", "sum"),
            ctr=("ctr", "max"),
        )
        .reindex(np.arange(len(se)), fill_value=0)
    )
    view = Timeline(se.UserID, se.SearchDate).view(ids, ends, w)
    view.features(
        dest,
        "request",
        {
            "ads": by.impressions,
            "any": by.click > 0,
            "multi": by.click > 1,
            "expected": by.ctr,
        },
        last=(1,),
    )
    ads = db["AdsInfo"]
    categories = take(integers(ads.CategoryID), integers(v.AdID), -1)
    vip = integers(v.UserID)
    for c in ("IPID", "AdID"):
        group = integers(v[c])
        vt = Timeline(group, v.ViewDate)
        past = vt.view(group, seconds(v.ViewDate), [4]).counts[4]
        vv = Timeline(vip, v.ViewDate).view(ids, ends, [4, 0])
        vv.features(dest, c + "pop", {"n": np.log1p(past)}, last=(1,))
    # Distinct-day and distinct-category visit histories retain information beyond
    # repeated ad impressions.
    tmp = pd.DataFrame(
        {
            "u": vip,
            "date": v.ViewDate.dt.floor("D"),
            "cat": categories,
            "ad": integers(v.AdID),
            "time": v.ViewDate,
        }
    )
    group = tmp.groupby(["u", "date"], sort=False)
    daily = group.agg(
        categories=("cat", "nunique"),
        ads=("ad", "nunique"),
        visits=("ad", "size"),
        t=("time", "max"),
    ).reset_index()
    vw = Timeline(daily.u, daily.t).view(ids, ends, [4, 10, 0])
    vw.features(
        dest,
        "visitday",
        {c: daily[c] for c in ("categories", "ads", "visits")},
        last=(1,),
    )
