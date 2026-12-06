"""Merchandise-language features and historically observed demand for similar goods."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.sparse import csr_matrix
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer

from .history import DAY, Timeline, integers, numbers, seconds, take


def language(ds: str, catalog: pd.DataFrame) -> tuple[csr_matrix, np.ndarray]:
    """Represent merchandise descriptions with TF-IDF and latent text axes."""
    hm = ds == "rel-hm"
    if hm:
        title = catalog.prod_name.fillna("")
        description = (
            catalog.detail_desc.fillna("")
            + " "
            + catalog.product_type_name.fillna("")
            + " "
            + catalog.department_name.fillna("")
            + " "
            + catalog.colour_group_name.fillna("")
        )
        catalog.product_type_no.to_numpy()
        text = title + " " + title + " " + description
    else:
        title = catalog.title.fillna("")
        cats = catalog.category.map(
            lambda v: (
                " ".join(str(x) for x in v) if isinstance(v, (list, np.ndarray)) else ""
            )
        )
        brand = catalog.brand.fillna("").astype(str)
        text = (
            title
            + " "
            + title
            + " "
            + cats
            + " "
            + brand
            + " "
            + catalog.description.fillna("").astype(str).str.slice(0, 350)
        )
    terms = TfidfVectorizer(
        ngram_range=(1, 2),
        min_df=5,
        max_features=32000,
        sublinear_tf=True,
        dtype=np.float32,
        strip_accents="unicode",
    )
    M = terms.fit_transform(text)
    SVD = TruncatedSVD(n_components=24, random_state=0, n_iter=4)
    z = SVD.fit_transform(M)
    del text, SVD
    return M, z


def merchandise(
    ds: str,
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    train: pd.DataFrame,
    ids: np.ndarray,
    ends: np.ndarray,
    dest: dict[str, np.ndarray],
) -> None:
    """Combine item language, historical word-level demand and buyer behavior."""
    hm = ds == "rel-hm"
    items = db["article" if hm else "product"]
    tx = db["transactions" if hm else "review"]
    item = task.entity_table in ("article", "product")
    k = "article_id" if hm else "product_id"
    u = "customer_id"
    when = "t_dat" if hm else "review_time"
    pid = integers(tx[k])
    who = integers(tx[u])
    times = seconds(tx[when])
    n = len(items)
    h = task.timedelta.days
    M, Z = language(ds, items)
    if item:
        for j in range(Z.shape[1]):
            dest["merch_axis" + str(j)] = take(Z[:, j], ids)
        fitted = integers(train[task.entity_col])
        maturity = seconds(train[task.time_col] + task.timedelta)
        y = numbers(train[task.target_col])
        if hm:
            labels = np.log1p(y * 35)
        elif task.task_type.name == "REGRESSION":
            labels = np.log1p(
                y
                / np.maximum(
                    np.nan_to_num(take(numbers(items.price), fitted), nan=15.0), 0.01
                )
            )
        else:
            labels = y
        # Query terms interact only with aggregates from previously completed label
        # horizons.
        for t in np.unique(ends):
            sel = ends == t
            q = ids[sel]
            ok = (maturity <= t) & (fitted >= 0)
            if not ok.any():
                for w in (1, 5, 0):
                    dest.setdefault(
                        f"merch_target{w}", np.full(len(ids), np.nan, dtype="float32")
                    )
                continue
            for wh in (1, 5, 0):
                ix = ok & (maturity > t - h * wh * DAY) if wh else ok
                if not ix.any():
                    continue
                count = np.bincount(fitted[ix], minlength=n)
                total = np.bincount(fitted[ix], weights=labels[ix], minlength=n)
                cnt = np.asarray(M.T @ count)
                sums = np.asarray(M.T @ total)
                avg = labels[ix].mean()
                prior = (sums + 12 * avg) / (cnt + 12)
                qq = M[q]
                val = np.asarray(qq @ prior).ravel() / np.maximum(
                    np.asarray(qq.sum(axis=1)).ravel(), 1e-8
                )
                dest.setdefault(
                    f"merch_target{wh}", np.full(len(ids), np.nan, dtype="float32")
                )[sel] = val
    else:
        tl = Timeline(who, tx[when])
        v = tl.view(ids, ends, [h, 4 * h, 0])
        pp = pid[tl.order]
        for j in range(12):
            values = take(Z[:, j], pp, 0)
            s = v.sums(values)
            for w in (h, 0):
                dest[f"merch_taste{j}_{w}"] = s[w] / np.maximum(v.counts[w], 1)
            dest[f"merch_recent{j}"] = v.lag(values)
    # First-time and repeat customers for each stock item, or recent and established
    # titles for each buyer.
    positive = (who >= 0) & (pid >= 0)
    ix = np.flatnonzero(positive)
    order = ix[np.lexsort((times[ix], pid[ix], who[ix]))]
    is_repeat = np.zeros(len(times), dtype=bool)
    is_repeat[order[1:]] = (who[order[:-1]] == who[order[1:]]) & (
        pid[order[:-1]] == pid[order[1:]]
    )
    by = who if item else pid
    other = Timeline(by, tx[when])
    ow = other.view(by, times, [h, 4 * h, 0])
    age = (times - take(other.time, ow.first)) / DAY
    target = pid if item else who
    tv = Timeline(target, tx[when]).view(ids, ends, [h, 4 * h, 0])
    tv.features(
        dest,
        "opposite_history",
        {
            "repeat": is_repeat,
            "brandnew": age <= 2,
            "new": age <= h,
            "old": age > 365,
            "heavy": ow.counts[h] >= 5,
            "age": np.log1p(age.clip(0)),
        },
        last=(1, 3),
    )
    # Absolute calendar trends matter when the next forecast spans a retail seasonal
    # boundary.
    dates = pd.DatetimeIndex(ends.astype("datetime64[s]"))
    dest["calendar_month"] = dates.month.to_numpy()
    dest["calendar_day"] = dates.day.to_numpy()
    dest["calendar_doy"] = dates.dayofyear.to_numpy()
    dest["calendar_to_yearend"] = 365.25 - dates.dayofyear.to_numpy()
