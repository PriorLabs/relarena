"""Marketplace activity shared by devices, network addresses, and search terms."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask

from .history import DAY, Timeline, integers, numbers, seconds, take


def marketplace(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Aggregate click propensities for observed addresses, devices and search terms."""
    info = db["SearchInfo"]
    stream = db["SearchStream"]
    visits = db["VisitStream"]
    users = db["UserInfo"]
    sid = integers(stream.SearchID)
    show = numbers(stream.ObjectType) == 3
    good = (sid >= 0) & show
    click = numbers(stream.IsClick) == 1
    impressions = np.bincount(sid[good], minlength=len(info))
    clicks = np.bincount(sid[good & click], minlength=len(info))
    ctr = np.nan_to_num(numbers(stream.HistCTR), nan=0.0)
    expected = np.bincount(sid[good], weights=ctr[good], minlength=len(info))
    person = integers(info.UserID)
    ip = integers(info.IPID)
    terms = info.SearchQuery.fillna("").str.lower().str.strip()
    word_id = pd.factorize(terms, sort=False)[0]
    keys = {
        "ip": ip,
        "query": word_id,
        "category": integers(info.CategoryID),
        "location": integers(info.LocationID),
    }
    for key in ("UserDeviceID", "UserAgentID", "UserAgentOSID", "UserAgentFamilyID"):
        keys[key] = take(integers(users[key]), person, -1).astype("int64")
    if task.entity_col == "AdID":
        ad = integers(stream.AdID)
        eligible = (ad >= 0) & good
        tls = Timeline(ad[eligible], stream.SearchDate[eligible])
        view = tls.view(ids, ends, [2, 4, 0])
        j = sid[eligible]
        marks = {
            "other_impressions": impressions[j],
            "hist_expected": expected[j],
            "position": numbers(stream.Position)[eligible],
            "user": person[j],
        }
        view.features(dest, "adrequest", marks, last=(1, 3))
        for col in ("Price", "CategoryID", "LocationID"):
            vals = db["AdsInfo"][col]
            group = (
                integers(vals)
                if col != "Price"
                else np.round(np.log1p(vals.fillna(0).clip(0, 1e9)) * 3).to_numpy(
                    dtype=int
                )
            )
            history = take(group, ad[eligible], -1).astype(int)
            qgroup = take(group, ids, -1).astype(int)
            v = Timeline(history, stream.SearchDate[eligible]).view(
                qgroup, ends, [2, 4, 0]
            )
            v.features(
                dest,
                "adgroup_" + col,
                {"click": click[eligible], "expected": ctr[eligible]},
            )
        return
    # Build dated source histories once. A user's future records never participate in a
    # query.
    tsec = seconds(info.SearchDate)
    order = np.argsort(tsec, kind="stable")
    time = tsec[order]
    person_s = person[order]
    key_sorted = {k: v[order] for k, v in keys.items()}
    nv = len(users)
    vperson = integers(visits.UserID)
    vip = integers(visits.IPID)
    vt = seconds(visits.ViewDate)
    search_count = impressions[order]
    search_clicks = clicks[order]
    ex = expected[order]
    for t in np.unique(ends):
        mask = ends == t
        q = ids[mask]
        right = int(np.searchsorted(time, t, side="right"))

        def save(key: str, vals: np.ndarray) -> None:
            dest.setdefault(key, np.full(len(ids), np.nan, dtype="float32"))[mask] = (
                vals
            )

        for w in (4, 0):
            left = int(np.searchsorted(time, t - w * DAY, side="right")) if w else 0
            ix = slice(left, right)
            u = person_s[ix]
            valid = u >= 0
            if not valid.any():
                continue
            # Use past visits to recover a user's address even in the absence of a
            # previous search.
            vm = (vt <= t) & (vperson >= 0) & (vip >= 0)
            vm &= vt > t - w * DAY if w else True
            last_ip = np.full(nv, -1, dtype="int64")
            vi = np.flatnonzero(vm)
            vi = vi[np.argsort(vt[vi], kind="stable")]
            last_ip[vperson[vi]] = vip[vi]
            for k, raw in key_sorted.items():
                g = raw[ix]
                use = valid & (g >= 0)
                ug = u[use]
                gg = g[use]
                if not len(gg):
                    continue
                # Compress high-cardinality addresses to an index built entirely on
                # fitting history.
                cats, gi = np.unique(gg, return_inverse=True)
                nn = np.bincount(gi)
                n_show = np.bincount(gi, weights=search_count[ix][use])
                n_click = np.bincount(gi, weights=search_clicks[ix][use])
                rate = (n_click + 0.75) / (n_show + 65.0)
                anyrate = (
                    np.bincount(gi, weights=search_clicks[ix][use] > 0) + 0.7
                ) / (nn + 25.0)
                opportunity = (n_show + 12) / (nn + 15)
                usern = np.maximum(1, np.bincount(ug, minlength=nv))
                last = np.full(nv, -1, dtype=int)
                last[ug] = gi
                if k in users.columns:
                    lookup = take(integers(users[k]), q, -1).astype(int)
                    im = np.searchsorted(cats, lookup)
                    direct = np.where(
                        (im < len(cats)) & (cats[im.clip(0, len(cats) - 1)] == lookup),
                        im,
                        -1,
                    )
                elif k == "ip":
                    lookup = last_ip[q]
                    im = np.searchsorted(cats, lookup)
                    fallback = np.where(
                        (im < len(cats)) & (cats[im.clip(0, len(cats) - 1)] == lookup),
                        im,
                        -1,
                    )
                    direct = np.where(last[q] >= 0, last[q], fallback)
                else:
                    direct = last[q]
                for label, metric in [
                    ("ctr", rate),
                    ("persearch", anyrate),
                    ("exposures", opportunity),
                    ("frequency", np.log1p(nn)),
                ]:
                    save(f"peer_{k}_{label}_{w}", take(metric, direct))
                    mean = np.bincount(ug, weights=metric[gi], minlength=nv) / usern
                    save(f"peer_{k}_{label}_avg{w}", mean[q])
            for prefix, prior, den in [
                ("click", search_clicks[ix], search_count[ix]),
                ("sessions", search_clicks[ix] > 0, np.ones(len(u))),
                ("expect", ex[ix], np.ones(len(u))),
            ]:
                a = np.bincount(u[valid], weights=prior[valid], minlength=nv)
                b = np.bincount(u[valid], weights=den[valid], minlength=nv)
                save(f"user_{prefix}_{w}", (a[q] + 0.5) / (b[q] + 15))
