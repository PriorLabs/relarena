"""Friendship communities, recurring invitations and empirical active-week outcomes."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.sparse import coo_matrix, csr_matrix, diags
from sklearn.cluster import MiniBatchKMeans
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

from .history import DAY, integers, numbers, seconds, take
from .retail import labeled_groups


def friend_representation(
    db: dict[str, pd.DataFrame],
) -> tuple[np.ndarray, dict[int, np.ndarray], csr_matrix]:
    """Embed the phase's known friendship graph and cluster connected users."""
    n = len(db["users"])
    sf = db["user_friends"][["user", "friend"]].dropna()
    a = integers(sf.user)
    b = integers(sf.friend)
    G = (
        coo_matrix((np.ones(len(a), dtype="float32"), (a, b)), shape=(n, n))
        .tocsr()
        .sign()
    )
    S = (G + G.T).sign()
    degree = np.asarray(S.sum(axis=1)).ravel()
    d = diags(1 / np.sqrt(np.maximum(degree, 1)))
    S = (d @ S @ d).tocsr()
    svd = TruncatedSVD(40, n_iter=6, random_state=0)
    Z = svd.fit_transform(S)
    Z = normalize(Z, copy=False)
    community = {}
    for k in (24, 96):
        cluster = MiniBatchKMeans(k, random_state=0, batch_size=2048, n_init=3)
        good = degree > 0
        labels = np.full(n, -1, dtype=int)
        labels[good] = cluster.fit_predict(Z[good])
        community[k] = labels
    return Z, community, G


def extra_event(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    train: pd.DataFrame,
    ids: np.ndarray,
    ends: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Summarize prior active weeks, community rates and pending invitations."""
    users = db["users"]
    n = len(users)
    a = db["event_attendees"]
    a = a[a.user_id.notna()]
    user = integers(a.user_id)
    tm = seconds(a.start_time)
    st = a.status.to_numpy()
    yes = (st == "yes") | (st == "maybe")
    inv = st == "invited"
    Z, comm, G = friend_representation(db)
    for j in range(Z.shape[1]):
        dest["friend_svd" + str(j)] = take(Z[:, j], ids)
    groups = {
        "locale": users.locale,
        "location": users.location,
        "joinedweek": users.joinedAt.dt.floor("7D"),
        "birthyear": users.birthyear,
    }
    for k, c in comm.items():
        dest["cat_community" + str(k)] = take(c, ids)
        groups["comm" + str(k)] = pd.Series(c)
    labeled_groups(task, train, ids, ends, groups, dest)
    # Complete-week labels updated daily: active-week denominators explicitly match the
    # task's sampling rule.
    start = int(tm.min() // DAY)
    endday = int(tm.max() // DAY)
    start = max(start, endday - 366)
    valid = (tm // DAY >= start) & (tm // DAY <= endday)
    days = (tm[valid] // DAY - start).astype(int)
    nu, ui = np.unique(user[valid], return_inverse=True)
    nd = endday - start + 2
    shape = (len(nu), nd)
    bins = ui * nd + days

    def counts(w: np.ndarray) -> np.ndarray:
        return np.bincount(bins, weights=w, minlength=shape[0] * shape[1]).reshape(
            shape
        )

    nc = counts(np.ones(valid.sum()))
    ny = counts(yes[valid])
    ni = counts(inv[valid])
    uid = np.full(n, -1, dtype=int)
    uid[nu] = np.arange(len(nu))

    def rolling(xx: np.ndarray, width: int) -> np.ndarray:
        cs = np.column_stack([np.zeros(len(xx)), xx.cumsum(axis=1)])
        z = np.arange(nd)
        return cs[:, z + 1] - cs[:, np.maximum(0, z + 1 - width)]

    # Exclude the anchor's partial calendar day. All columns here describe completed
    # days.
    cnt = rolling(nc, 7)
    cy = rolling(ny, 7)
    ci = rolling(ni, 7)
    active = cnt > 0
    past = rolling(ny, 14)
    prev = np.zeros_like(past)
    prev[:, 7:] = past[:, :-7]
    repeat = active & (prev > 0)
    qid = uid[ids]
    ok = qid >= 0
    qday = np.clip((ends // DAY - start - 1).astype(int), 0, nd - 1)
    signals = {
        "active": active,
        "repeat": repeat,
        "attend": active & (cy > 0),
        "twoyes": active & (cy > 1),
        "ignore": active & (ci > 2),
        "r_yes": repeat & (cy > 0),
        "r_inv": repeat & (ci > 2),
        "invited": active & (ci > 0),
        "burst": active & (cnt >= 3),
        "count": cy,
        "n_inv": ci,
    }
    for w in (14, 35, 84, 210):
        ag = {k: rolling(z, w) for k, z in signals.items()}
        for k in (
            "attend",
            "twoyes",
            "ignore",
            "r_yes",
            "r_inv",
            "invited",
            "burst",
            "count",
            "n_inv",
        ):
            den = ag["repeat"] if k.startswith("r_") else ag["active"]
            rate = (ag[k] + 0.8) / (den + 2.5)
            value = np.full(len(ids), np.nan, dtype="float32")
            value[ok] = rate[qid[ok], qday[ok]]
            dest[f"activeweek_{k}{w}"] = value
    # Unresolved interest records are informative even when their event has not entered
    # the censored calendar.
    interest = db["event_interest"]
    it = seconds(interest.timestamp)
    who = integers(interest.user)
    event = integers(interest.event)
    etime = take(seconds(db["events"].start_time), event, 2**60)
    sflag = numbers(interest.interested)
    invited = numbers(interest.invited)
    prior_active = rolling(active, 70)
    prior_events = {
        k: rolling(signals[key], 70)
        for k, key in [("attend", "attend"), ("ignore", "ignore"), ("repeat", "r_yes")]
    }
    for t in np.unique(ends):
        sel = ends == t
        idx = ids[sel]
        pending = (it <= t) & (etime > t) & (who >= 0)
        for k, flt in [
            ("all", pending),
            ("interested", pending & (sflag == 1)),
            ("invited", pending & (invited == 1)),
        ]:
            cc = np.bincount(who[flt], minlength=n)
            dest.setdefault("pending_" + k, np.zeros(len(ids), dtype="float32"))[
                sel
            ] = cc[idx]
        # Propagate week-conditioned behavior over the observed friendship network.
        day = min(max(int(t // DAY - start - 1), 0), nd - 1)
        base = np.zeros(n)
        base[nu] = prior_active[:, day]
        for k, series in prior_events.items():
            num = np.zeros(n)
            num[nu] = series[:, day]
            for label, gg in [("out", G), ("in", G.T)]:
                den = np.asarray(gg @ base)
                val = (np.asarray(gg @ num) + 1) / (den + 3)
                dest.setdefault(
                    "friend_week_" + k + label, np.zeros(len(ids), dtype="float32")
                )[sel] = val[idx]
