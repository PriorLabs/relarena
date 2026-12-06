"""Measure historical Stack Exchange voting, writing, editing and badge activity."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask

from .history import (
    DAY,
    Timeline,
    activity,
    category,
    divide,
    integers,
    numbers,
    seconds,
    static,
    take,
)


def stack(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Summarize historical user and post activity at each forecast origin."""
    p = db["posts"]
    u = db["users"]
    votes = db["votes"]
    cm = db["comments"]
    badges = db["badges"]
    hist = db["postHistory"]
    links = db["postLinks"]
    wd = (7, 28, 91, 182, 365, 730, 0)
    if task.entity_table == "posts":
        static(dest, p, ids, ["PostTypeId"], [], ["Title", "Body", "Tags"])
        dest["post_age"] = (ends - take(seconds(p.CreationDate), ids)) / DAY
        dest["cat_tag"] = take(
            category(p.Tags.str.extract(r"<([^>]+)>", expand=False)), ids
        )
        for name, signal in [
            ("up", votes.VoteTypeId == 2),
            ("down", votes.VoteTypeId == 3),
            ("favorite", votes.VoteTypeId == 5),
        ]:
            activity(
                dest,
                name,
                votes.loc[signal],
                "PostId",
                "CreationDate",
                ids,
                ends,
                wd,
                days=(name == "up"),
            )
        activity(
            dest, "comment", cm, "PostId", "CreationDate", ids, ends, wd, days=True
        )
        activity(dest, "answer", p, "ParentId", "CreationDate", ids, ends, wd)
        activity(dest, "edit", hist, "PostId", "CreationDate", ids, ends, wd)
        activity(dest, "link", links, "RelatedPostId", "CreationDate", ids, ends, wd)
        author = take(integers(p.OwnerUserId), ids, -1).astype("int64")
        activity(
            dest,
            "authorpost",
            p,
            "OwnerUserId",
            "CreationDate",
            author,
            ends,
            [91, 365, 0],
        )
    else:
        static(
            dest,
            u,
            ids,
            ["AccountId"],
            [],
            ["Location", "AboutMe", "WebsiteUrl", "DisplayName"],
        )
        age = (ends - take(seconds(u.CreationDate), ids)) / DAY
        dest["account_age"] = age
        dest["days_to_anniversary"] = 365.25 - (age % 365.25)
        for name, df, person, t, marks in [
            ("post", p, "OwnerUserId", "CreationDate", {"answer": p.PostTypeId == 2}),
            ("comment", cm, "UserId", "CreationDate", {}),
            ("vote", votes, "UserId", "CreationDate", {}),
            ("edit", hist, "UserId", "CreationDate", {}),
            (
                "badge",
                badges,
                "UserId",
                "Date",
                {
                    "gold": badges.Class == 1,
                    "silver": badges.Class == 2,
                    "tag": badges.TagBased,
                },
            ),
        ]:
            activity(
                dest,
                name,
                df,
                person,
                t,
                ids,
                ends,
                wd,
                marks,
                last=(1, 2, 5, 10, 30),
                days=True,
            )
        owner = take(integers(p.OwnerUserId), integers(votes.PostId), -1).astype(
            "int64"
        )
        types = numbers(votes.VoteTypeId)
        received = Timeline(owner, votes.CreationDate)
        received.view(ids, ends, wd).features(
            dest,
            "received",
            {"up": types == 2, "accepted": types == 1, "down": types == 3},
        )
        for name, mask in [
            ("yearling", badges.Name == "Yearling"),
            (
                "notable",
                badges.Name.isin(
                    ["Notable Question", "Popular Question", "Famous Question"]
                ),
            ),
            (
                "nice",
                badges.Name.isin(
                    ["Nice Answer", "Nice Question", "Good Answer", "Good Question"]
                ),
            ),
            ("fanatic", badges.Name.isin(["Enthusiast", "Fanatic"])),
            (
                "auto",
                badges.Name.isin(
                    ["Autobiographer", "Informed", "Editor", "Supporter", "Student"]
                ),
            ),
        ]:
            activity(
                dest,
                name,
                badges.loc[mask],
                "UserId",
                "Date",
                ids,
                ends,
                [91, 365, 0],
                last=(1,),
            )
        dest["yearling_next"] = 365.25 - (dest["yearling_ago1"] % 365.25)
        dest["active_days"] = np.minimum.reduce(
            [
                np.nan_to_num(dest[k + "_ago1"], nan=1e5)
                for k in ("post", "vote", "comment", "edit")
            ]
        )
        for col in ("post", "badge", "comment", "vote"):
            dest[col + "_rate"] = divide(
                dest[col + "_n91"] + 0.2, dest[col + "_n365"] + 1
            )
