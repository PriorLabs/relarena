"""Renewal estimates of future contributions and progress towards post-score badges."""

from __future__ import annotations

import numpy as np
import pandas as pd
from numpy.typing import ArrayLike
from relbench.base import EntityTask
from scipy.special import expit

from .history import DAY, Timeline, integers, seconds, take


def renewal(
    times: ArrayLike,
    persons: np.ndarray,
    n: int,
    ids: np.ndarray,
    ends: np.ndarray,
    dest: dict[str, np.ndarray],
    prefix: str,
    horizon: int,
    static_time: np.ndarray | None = None,
) -> None:
    """Estimate return probabilities and time between events."""
    good = (persons >= 0) & (persons < n)
    dates = times[good] // DAY
    people = persons[good]
    # Collapse multiple actions on one date to one opportunity to return.
    raw = (
        pd.DataFrame({"u": people, "d": dates})
        .groupby(["u", "d"])
        .size()
        .rename("freq")
        .reset_index()
    )
    tt = raw.d.to_numpy() * DAY
    uu = integers(raw.u)
    tline = Timeline(uu, tt.astype("datetime64[s]"))
    periods = (14, 45, 91, 182, 365, 730, 0)
    v = tline.view(ids, ends, periods)
    ne = v.counts[0]
    first = take(tline.time, v.first)
    last = v.lag(tline.time)
    lapsed = (ends - last) / DAY
    span = np.maximum((last - first) / DAY, 0.0)
    age = np.maximum((ends - first) / DAY, 0.0)
    for r, alpha, a, b in [
        (0.22, 15.0, 0.35, 2.0),
        (0.55, 70.0, 0.7, 1.3),
        (1.3, 140.0, 0.6, 3.0),
        (0.15, 45.0, 1.4, 1.2),
    ]:
        x = np.maximum(ne - 1, 0)
        risk = np.log(a / (b + np.maximum(x - 1, 0))) + (r + x) * np.log1p(
            np.nan_to_num(lapsed) / (alpha + np.nan_to_num(span))
        )
        alive = np.where(x > 0, expit(-risk), 1.0)
        future = 1 - np.power(1 + horizon / (alpha + np.nan_to_num(age)), -(r + x))
        dest[f"{prefix}_survival{r}"] = np.where(ne > 0, alive * future, np.nan)
    gaps = np.r_[np.nan, np.diff(tt) / DAY]
    gaps[np.r_[True, uu[1:] != uu[:-1]]] = np.nan
    for w in (91, 365, 0):
        gmean = v.sums(np.nan_to_num(np.log1p(gaps[tline.order])))[w] / np.maximum(
            v.sums(np.isfinite(gaps[tline.order]))[w], 1
        )
        g2 = v.sums(np.nan_to_num(np.log1p(gaps[tline.order]) ** 2))[w] / np.maximum(
            v.sums(np.isfinite(gaps[tline.order]))[w], 1
        )
        disp = np.sqrt(np.maximum(g2 - gmean * gmean, 0))
        dest[f"{prefix}_gapmean{w}"] = gmean
        dest[f"{prefix}_gaprisk{w}"] = (np.log1p(np.maximum(lapsed, 0)) - gmean) / (
            disp + 0.55
        )
    # Empirical recency models with several half-lives. Histories have fixed phase
    # cutoffs.
    for hl in (14, 45, 135, 365):
        lagged = np.zeros(len(ids))
        lc = np.zeros(len(ids))
        for k in (0, 1, 2, 3, 4, 6, 9, 13):
            c = tline.view(ids, ends - k * hl * DAY, [hl]).counts[hl]
            lagged += np.exp(-k) * c
            lc += np.exp(-k) * (c > 0)
        dest[f"{prefix}_exp{hl}"] = lagged
        dest[f"{prefix}_persistence{hl}"] = lc
    for k in (1, 2, 3, 5, 10, 20, 40):
        dest[f"{prefix}_return{k}"] = (ends - v.lag(tline.time, k)) / DAY
    for k in (2, 4, 8):
        days = (ends - v.lag(tline.time, k)) / DAY
        dest[f"{prefix}_rhythm{k}"] = (lapsed + 1) / (
            np.maximum(days - lapsed, 0) / (k - 1) + 1
        )
    if static_time is not None:
        dest[f"{prefix}_activation_delay"] = np.where(
            ne > 0, (first - take(static_time, ids)) / DAY, np.nan
        )


def survival(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    train: pd.DataFrame,
    ids: np.ndarray,
    ends: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Forecast contributions, votes and progress toward individual badge thresholds."""
    posts = db["posts"]
    votes = db["votes"]
    comments = db["comments"]
    badges = db["badges"]
    db["postHistory"]
    users = db["users"]
    typ = integers(votes.VoteTypeId)
    pid = integers(votes.PostId)
    vt = seconds(votes.CreationDate)
    created = seconds(posts.CreationDate)
    uid = integers(posts.OwnerUserId)
    h = task.timedelta.days
    if task.entity_table == "posts":
        up = typ == 2
        renewal(vt[up], pid[up], len(posts), ids, ends, dest, "voteprocess", h, created)
        return
    ctime = seconds(users.CreationDate)
    n = len(users)
    vp = integers(votes.UserId)
    cuser = integers(comments.UserId)
    ct = seconds(comments.CreationDate)
    bu = integers(badges.UserId)
    bt = seconds(badges.Date)
    owner = take(uid, pid, -1).astype(int)
    action_t = np.r_[created, ct, vt]
    action_p = np.r_[uid, cuser, vp]
    renewal(action_t, action_p, n, ids, ends, dest, "contributions", h, ctime)
    renewal(bt, bu, n, ids, ends, dest, "awards", h, ctime)
    renewal(vt[typ == 2], owner[typ == 2], n, ids, ends, dest, "feedback", h, ctime)
    # Remaining upvotes to existing question/answer milestones for each member's
    # portfolio.
    for t in np.unique(ends):
        m = ends == t
        q = ids[m]
        past = (vt <= t) & (pid >= 0)
        point = np.bincount(
            pid[past],
            weights=(typ[past] == 2).astype(float) - (typ[past] == 3),
            minlength=len(posts),
        )
        recent = past & (vt > t - 183 * DAY)
        velocity = np.bincount(
            pid[recent], weights=(typ[recent] == 2), minlength=len(posts)
        )
        valid = (uid >= 0) & (created <= t)
        user = uid[valid]
        s = point[valid]
        v = velocity[valid]
        for bound in (10, 25, 100):
            remain = bound - s
            proximity = (remain > 0) * np.exp(-np.maximum(remain - 1, 0) / 2.5)
            rate = proximity * (v + 0.1) / (np.maximum(remain, 1))
            mx = np.zeros(n)
            np.maximum.at(mx, user, rate)
            for k, vals in [
                ("max", mx),
                ("sum", np.bincount(user, weights=rate, minlength=n)),
                (
                    "close",
                    np.bincount(
                        user, weights=(remain > 0) & (remain <= 3), minlength=n
                    ),
                ),
            ]:
                dest.setdefault(
                    f"milestone_{bound}_{k}", np.zeros(len(ids), dtype="float32")
                )[m] = vals[q]
