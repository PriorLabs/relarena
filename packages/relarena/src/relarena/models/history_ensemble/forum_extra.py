"""Build thread-level activity, reputation, badges and profile features."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask

from .history import DAY, Timeline, divide, integers, numbers, seconds, take


def forum_extra(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    train: pd.DataFrame,
    ids: np.ndarray,
    ends: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Measure reputation, question activity, notifications and earned badges."""
    p = db["posts"]
    v = db["votes"]
    cm = db["comments"]
    hist = db["postHistory"]
    u = db["users"]
    bad = db["badges"]
    owner = integers(p.OwnerUserId)
    parent = integers(p.ParentId)
    pid = integers(v.PostId)
    fields = numbers(v.VoteTypeId)
    post_time = seconds(p.CreationDate)
    vote_time = seconds(v.CreationDate)
    thread = np.where(parent >= 0, parent, np.arange(len(p)))
    win = (7, 28, 91, 182, 365, 730, 0)
    if task.entity_table == "posts":
        thread_vote = take(thread, pid, -1).astype("int64")
        types = take(integers(p.PostTypeId), pid)
        vc = Timeline(thread_vote, v.CreationDate).view(ids, ends, win)
        vc.features(
            dest,
            "threadvote",
            {
                "answerup": (types == 2) & (fields == 2),
                "accept": fields == 1,
                "up": fields == 2,
            },
            last=(1, 3, 7, 15),
        )
        for name, rows, keys, dates in [
            ("threadcomment", cm, integers(cm.PostId), cm.CreationDate),
            ("threadedit", hist, integers(hist.PostId), hist.CreationDate),
        ]:
            v0 = Timeline(take(thread, keys, -1).astype("int64"), dates).view(
                ids, ends, win
            )
            v0.features(dest, name, last=(1, 3, 7))
        ages = (vote_time - take(post_time, pid)) / DAY
        up = fields == 2
        for th in [3, 14, 60, 180]:
            keep = up & (ages > th)
            tbl = Timeline(pid[keep], v.CreationDate[keep]).view(
                ids, ends, [91, 365, 730, 0]
            )
            tbl.features(dest, f"organic{th}", last=(1, 3, 6))
            age = (ends - take(post_time, ids)) / DAY
            for k in (91, 365, 0):
                dest[f"organic_rate{th}_{k}"] = (
                    (tbl.counts[k] + 0.3)
                    / (np.maximum(0, (age - th).clip(max=k if k else np.inf)) + 50)
                    * 91
                )
        qowner = take(owner, ids, -1).astype("int64")
        received = Timeline(take(owner, pid, -1).astype("int64"), v.CreationDate).view(
            qowner, ends, [91, 365, 0]
        )
        received.features(dest, "askerrep", {"pos": fields == 2, "down": fields == 3})
        # Peer-group demand calculated from already matured labels, including
        # tag-specific seasonality.
        from .retail import labeled_groups

        tag = p.Tags.fillna("").str.extract(r"<([^>]+)>", expand=False)
        groups = {"tag": tag, "owner": p.OwnerUserId}
        labeled_groups(task, train, ids, ends, groups, dest)
    else:
        recv = take(owner, pid, -1).astype("int64")
        typ = take(integers(p.PostTypeId), pid)
        rep = np.select(
            [fields == 2, fields == 3, fields == 1, fields == 9],
            [10.0, -2.0, 15.0, 50.0],
            default=0.0,
        )
        rv = Timeline(recv, v.CreationDate).view(ids, ends, win)
        rv.features(
            dest,
            "reputation",
            {
                "rep": rep,
                "answerup": (typ == 2) & (fields == 2),
                "qup": (typ == 1) & (fields == 2),
            },
            last=(1, 3, 10, 25),
        )
        for w, tot in rv.sums(rep[rv.tl.order]).items():
            dest[f"reppoints{w}"] = tot
        for name, keys, dates in [
            (
                "answersreceived",
                take(owner, parent, -1).astype("int64"),
                p.CreationDate,
            ),
            (
                "commentsreceived",
                take(owner, integers(cm.PostId), -1).astype("int64"),
                cm.CreationDate,
            ),
            (
                "historyreceived",
                take(owner, integers(hist.PostId), -1).astype("int64"),
                hist.CreationDate,
            ),
        ]:
            view = Timeline(keys, dates).view(ids, ends, win)
            view.features(dest, name, last=(1, 3, 10))
        # Model browsing and contributing as separate streams. Distinct active days
        # estimate regularity.
        docs = [
            (owner, p.CreationDate),
            (integers(cm.UserId), cm.CreationDate),
            (integers(v.UserId), v.CreationDate),
            (integers(hist.UserId), hist.CreationDate),
        ]
        users = np.concatenate([x for x, t in docs])
        dates = np.concatenate([np.asarray(t, dtype="datetime64[s]") for x, t in docs])
        daily = pd.DataFrame({"u": users, "d": dates.astype("datetime64[D]")})
        daily = daily[daily.u >= 0].groupby(["u", "d"]).size().rename("n").reset_index()
        tt = seconds(daily.d)
        uu = integers(daily.u)
        gap = np.where(
            np.r_[False, uu[:-1] == uu[1:]], np.r_[np.nan, np.diff(tt) / DAY], np.nan
        )
        vt = Timeline(daily.u, daily.d).view(ids, ends, win)
        vt.features(
            dest,
            "activitydays",
            {"n": daily.n, "gap": gap, "loggap": np.log1p(gap)},
            last=(1, 2, 3, 5, 10, 20, 50),
        )
        dest["gap_rel"] = divide(
            dest["activitydays_ago1"], dest["activitydays_gap_m0"] + 1
        )
        age = (ends - take(seconds(u.CreationDate), ids)) / DAY
        yearling = Timeline(
            bad.loc[bad.Name == "Yearling", "UserId"],
            bad.loc[bad.Name == "Yearling", "Date"],
        ).view(ids, ends, [0])
        ny = yearling.counts[0]
        dest["yearling_rep_margin"] = dest["reppoints0"] - 200 * (1 + ny)
        dest["yearling_age_margin"] = age - 365.25 * (1 + ny)
        dest["rep_per_year"] = (dest["reppoints0"] + 1) / (age / 365 + 1)
        # Badge families mark activity invisible to the raw votes table (site visits and
        # milestones).
        for k, sub in [
            ("visit", bad.Name.isin(["Enthusiast", "Fanatic", "Informed"])),
            (
                "writing",
                bad.Name.isin(
                    [
                        "Scholar",
                        "Student",
                        "Teacher",
                        "Guru",
                        "Nice Answer",
                        "Nice Question",
                        "Good Answer",
                        "Good Question",
                    ]
                ),
            ),
            (
                "social",
                bad.Name.isin(
                    [
                        "Commentator",
                        "Pundit",
                        "Supporter",
                        "Civic Duty",
                        "Electorate",
                        "Critic",
                    ]
                ),
            ),
            (
                "service",
                bad.Name.isin(
                    [
                        "Editor",
                        "Organizer",
                        "Citizen Patrol",
                        "Reviewer",
                        "Custodian",
                        "Deputy",
                    ]
                ),
            ),
            (
                "milestone",
                bad.Name.isin(
                    [
                        "Popular Question",
                        "Famous Question",
                        "Notable Question",
                        "Publicist",
                        "Announcer",
                        "Booster",
                        "Necromancer",
                        "Revival",
                    ]
                ),
            ),
        ]:
            x = Timeline(bad.UserId[sub], bad.Date[sub]).view(ids, ends, [91, 365, 0])
            x.features(dest, "badges_" + k, last=(1, 3))
        for k in (1, 2, 3, 4, 8):
            vs = vt.tl.view(ids, ends - k * 91 * DAY, [91])
            dest[f"active_quarter{k}"] = vs.counts[91]
        # Profile shape and text indicators: these features can be reproduced for a
        # single user.
        about = u.AboutMe.fillna("").str.lower()
        location = u.Location.fillna("").str.lower()
        display = u.DisplayName.fillna("")
        for word in (
            "http",
            "professor",
            "data",
            "student",
            "phd",
            "statistic",
            "research",
            "machine learning",
            "software",
            "math",
            "engineer",
        ):
            dest["profile_" + word] = take(
                about.str.contains(word, regex=False).to_numpy(), ids
            )
        dest["defaultname"] = take(
            display.str.fullmatch(r"user\d+", case=False).to_numpy(), ids
        )
        dest["country_len"] = take(location.str.len().to_numpy(), ids)
