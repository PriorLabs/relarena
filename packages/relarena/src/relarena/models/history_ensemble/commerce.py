"""Construct point-in-time retail and advertising event histories."""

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
    static,
    take,
)


def amazon(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Summarize historic review activity, reviewer behavior and product metadata."""
    review = db["review"]
    product = db["product"]
    customer = db["customer"]
    item = task.entity_table == "product"
    key = task.entity_col
    products = integers(review.product_id)
    price = take(numbers(product.price), products)
    rating = numbers(review.rating)
    marks = {
        "rating": rating,
        "verified": review.verified,
        "high": rating == 5,
        "low": rating <= 2,
    }
    if item:
        static(
            dest,
            product,
            ids,
            ["price"],
            ["brand"],
            ["title", "description", "category"],
        )
        cats = product.category.map(
            lambda x: x[-1] if isinstance(x, (list, np.ndarray)) and len(x) else None
        )
        dest["cat_genre"] = take(category(cats), ids)
    else:
        static(dest, customer, ids, [], [], ["customer_name"])
        marks["price"] = price
        marks["logprice"] = np.log1p(price)
    # Text lengths and repeated review dates help distinguish bulk reviewers.
    marks["textlen"] = review.review_text.str.len().fillna(0).to_numpy(dtype="float32")
    marks["summarylen"] = review.summary.str.len().fillna(0).to_numpy(dtype="float32")
    windows = (7, 28, 60, 91, 182, 365, 730, 0)
    v = activity(
        dest,
        "reviews",
        review,
        key,
        "review_time",
        ids,
        ends,
        windows,
        marks,
        last=(1, 2, 3, 5, 10, 20),
        days=True,
    )
    # Contributions from active counterparties summarize the historical reviewers or
    # titles.
    other = "customer_id" if item else "product_id"
    other_tl = Timeline(review[other], review.review_time)
    other_view = other_tl.view(
        integers(review[other]),
        np.asarray(review.review_time, dtype="datetime64[s]").astype("int64"),
        [91, 365, 0],
    )
    for w, count in other_view.counts.items():
        sums = v.sums(np.log1p(count[v.tl.order]))
        for period in (91, 365, 0):
            dest[f"other_n{w}_m{period}"] = divide(
                sums[period], v.counts[period]
            ).astype("float32")
    if item:
        # Freeze the group history at each row's cutoff, including novel/lapsed titles.
        for group, codes in [("genre", cats), ("brand", product.brand)]:
            c, _ = pd.factorize(codes, sort=False)
            group_ids = take(c, products, -1).astype("int64")
            q = take(c, ids, -1).astype("int64")
            view = Timeline(group_ids, review.review_time).view(
                q, ends, [28, 91, 365, 0]
            )
            view.features(dest, group, last=(1,), span=False)
            dest[f"{group}_trend"] = divide(view.counts[28] + 1, view.counts[91] + 3)
    dest["rate_recent"] = divide(v.counts[91] + 0.5, v.counts[365] + 2)


def hm(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Aggregate sales, channels, merchandise groups and prior-season demand."""
    tx = db["transactions"]
    article = db["article"]
    cust = db["customer"]
    item = task.entity_table == "article"
    r = integers(tx.article_id)
    prices = numbers(tx.price)
    if item:
        static(
            dest,
            article,
            ids,
            [
                "product_code",
                "product_type_no",
                "department_no",
                "section_no",
                "garment_group_no",
                "colour_group_code",
                "graphical_appearance_no",
            ],
            ["index_group_name", "product_group_name", "index_code"],
            ["detail_desc", "prod_name"],
        )
    else:
        static(
            dest,
            cust,
            ids,
            ["age", "FN", "Active"],
            ["club_member_status", "fashion_news_frequency"],
            [],
        )
    fields = {"price": prices, "online": numbers(tx.sales_channel_id) == 2}
    if not item:
        for c in ("index_group_no", "garment_group_no", "department_no"):
            fields[c] = take(numbers(article[c]), r)
    windows = (1, 2, 3, 5, 7, 10, 14, 21, 28, 42, 63, 91, 182, 364, 0)
    v = activity(
        dest,
        "sales",
        tx,
        task.entity_col,
        "t_dat",
        ids,
        ends,
        windows,
        fields,
        last=(1, 2, 3, 5, 10, 20, 50),
        days=True,
    )
    if item:
        for group in (
            "product_code",
            "product_type_no",
            "section_no",
            "colour_group_code",
            "department_no",
        ):
            c, _ = pd.factorize(article[group], sort=False)
            group_ids = take(c, r, -1).astype("int64")
            q = take(c, ids, -1).astype("int64")
            vw = Timeline(group_ids, tx.t_dat).view(q, ends, [3, 7, 14, 28, 91, 0])
            vw.features(dest, "group_" + group, last=(1,), span=True)
            dest["trend_" + group] = divide(vw.counts[7] + 1, vw.counts[28] + 4)
        # Same season last year where enough pre-cutoff history exists.
        seas = v.tl.view(ids, ends - 350 * DAY, [14, 35])
        seas.features(dest, "season", last=(1,), span=False)
    else:
        # Distinguish split baskets from independent shopping occasions and channels.
        for online in (True, False):
            sub = tx.loc[(tx.sales_channel_id == 2) == online]
            activity(
                dest,
                "channel" + str(int(online)),
                sub,
                "customer_id",
                "t_dat",
                ids,
                ends,
                [7, 28, 91, 0],
                days=True,
            )
    dest["weektrend"] = divide(v.counts[7] + 0.5, v.counts[28] + 2)


def avito(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    ids: np.ndarray,
    ends: np.ndarray,
    anchors: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Summarize ad exposures, searches, visits and phone requests."""
    streams = db["SearchStream"]
    search = db["SearchInfo"]
    ads = db["AdsInfo"]
    users = db["UserInfo"]
    views = db["VisitStream"]
    phones = db["PhoneRequestsStream"]
    ad = task.entity_table == "AdsInfo"
    wnd = (1, 2, 4, 7, 10, 0)
    if ad:
        static(
            dest,
            ads,
            ids,
            ["Price", "LocationID", "CategoryID", "IsContext"],
            [],
            ["Title"],
        )
        vw = activity(
            dest,
            "shows",
            streams,
            "AdID",
            "SearchDate",
            ids,
            ends,
            wnd,
            {
                "click": streams.IsClick,
                "ctr": streams.HistCTR,
                "pos": streams.Position,
                "context": numbers(streams.ObjectType) == 3,
            },
            days=True,
        )
        activity(dest, "visits", views, "AdID", "ViewDate", ids, ends, wnd, days=True)
        activity(
            dest, "phone", phones, "AdID", "PhoneRequestDate", ids, ends, wnd, days=True
        )
    else:
        static(dest, users, ids, users.columns.drop("UserID"), [], [])
        activity(
            dest,
            "search",
            search,
            "UserID",
            "SearchDate",
            ids,
            ends,
            wnd,
            {
                "logged": search.IsUserLoggedOn,
                "qrylen": search.SearchQuery.str.len(),
                "location": search.LocationID,
                "cat": search.CategoryID,
            },
            days=True,
        )
        keys = integers(streams.SearchID)
        su = take(integers(search.UserID), keys, -1).astype("int64")
        click = numbers(streams.IsClick)
        tl = Timeline(su, streams.SearchDate)
        vw = tl.view(ids, ends, wnd)
        vw.features(
            dest,
            "stream",
            {
                "click": click,
                "position": streams.Position,
                "context": numbers(streams.ObjectType) == 3,
                "ctr": streams.HistCTR,
            },
        )
        hit = click == 1
        Timeline(su[hit], streams.SearchDate[hit]).view(ids, ends, wnd).features(
            dest, "clicked"
        )
        adids = integers(views.AdID)
        activity(
            dest,
            "visits",
            views,
            "UserID",
            "ViewDate",
            ids,
            ends,
            wnd,
            {
                "price": np.log1p(take(numbers(ads.Price), adids).clip(0, 1e9)),
                "cat": take(integers(ads.CategoryID), adids),
            },
            days=True,
        )
        activity(
            dest,
            "phone",
            phones,
            "UserID",
            "PhoneRequestDate",
            ids,
            ends,
            wnd,
            days=True,
        )
        # Distinct ads visited and sessions reveal the user's shopping intensity.
        vt = Timeline(views.UserID, views.ViewDate)
        vv = vt.view(ids, ends, wnd)
        sorted_ads = adids[vt.order]
        sorted_time = vt.time
        for name, signal in [
            ("newad", np.r_[1, np.diff(sorted_ads) != 0]),
            ("session", np.r_[1, np.diff(sorted_time) > 1800]),
        ]:
            for w, x in vv.sums(signal).items():
                dest[f"visit_{name}{w}"] = x.astype("float32")
