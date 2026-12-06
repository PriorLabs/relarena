"""Inductive context partitioning and categorical boosted trees."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask

from .estimators import (
    cat_predict,
    is_binary,
    pfn_predict,
    scales,
)


def categorical_tree(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Fit CatBoost with categorical statistics learned from training only."""
    from catboost import CatBoostClassifier, CatBoostRegressor, Pool

    binary = is_binary(task)
    unit = "unit" in method
    mult = scales(ds, name, xq) if unit else 1
    y = yt / scales(ds, name, xt) if unit else yt
    if not binary:
        y = np.log1p(y.clip(0))
    xt = xt.copy(deep=False)
    xq = xq.copy(deep=False)
    hints = {
        "rel-avito": [
            "UserAgentID",
            "UserDeviceID",
            "UserAgentOSID",
            "UserAgentFamilyID",
            "CategoryID",
            "LocationID",
        ],
        "rel-hm": [
            "product_type_no",
            "department_no",
            "section_no",
            "garment_group_no",
            "product_code",
            "colour_group_code",
        ],
        "rel-f1": ["entity_id"],
        "rel-event": [],
        "rel-trial": [],
        "rel-stack": [],
        "rel-amazon": [],
    }
    cats = [i for i in xt if i.startswith("cat_") or i in hints.get(ds, [])]
    if method.startswith("entitycat") and "entity_id" not in cats:
        cats.append("entity_id")
    for key in cats:
        xt[key] = xt[key].fillna(-999999).astype("int64").astype(str)
        xq[key] = xq[key].fillna(-999999).astype("int64").astype(str)
    loss = "Logloss" if binary else "Quantile:alpha=0.5"
    pars = dict(
        iterations=950,
        depth=6,
        learning_rate=0.045,
        l2_leaf_reg=6,
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        loss_function=loss,
        counter_calc_method="SkipTest",
        max_ctr_complexity=1,
    )
    if len(xt) > 100000:
        pars.update(task_type="GPU", devices="0", gpu_ram_part=0.35)
    mdl = (CatBoostClassifier if binary else CatBoostRegressor)(**pars)
    mdl.fit(Pool(xt, y, cat_features=cats))
    p = (
        mdl.predict_proba(Pool(xq, cat_features=cats))[:, 1]
        if binary
        else np.expm1(mdl.predict(Pool(xq, cat_features=cats)))
    )
    return p * mult


def period(x: pd.DataFrame) -> np.ndarray:
    """Recover the fractional year used to sample recent training periods."""
    return x.year.to_numpy() + (
        np.arctan2(x.season_sin, x.season_cos) % (2 * np.pi)
    ) / (2 * np.pi)


def recent_fit(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Fit an estimator on eligible examples near the training cutoff."""
    t = period(xt)
    limit = {
        "rel-f1": 13,
        "rel-avito": 0.02,
        "rel-event": 0.20,
        "rel-hm": 0.35,
        "rel-stack": 3.5,
        "rel-trial": 6.0,
        "rel-amazon": 2.5,
    }[ds]
    use = t >= np.max(t) - limit
    if use.sum() < 2000:
        use = np.ones(len(t), dtype=bool)
    return (
        pfn_predict(
            ds,
            name,
            task,
            xt.loc[use],
            yt[use],
            xq,
            "pfnlarge" + ("unit" if "unit" in method else ""),
            seed,
        )
        if "pfn" in method
        else cat_predict(
            ds,
            name,
            task,
            xt.loc[use],
            yt[use],
            xq,
            "unitlog" if "unit" in method else ("cat" if is_binary(task) else "log"),
            seed,
        )
    )


def context_expert(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    # Partition conditional distributions by entity history or exposure. Quantile
    # boundaries come only from fitting rows.
    """Partition training contexts by historical exposure with global shrinkage."""
    preferred = {
        "rel-f1": "race_n0",
        "rel-amazon": "reviews_n91",
        "rel-hm": "sales_n28",
        "rel-avito": ("shows_n0" if name == "ad-ctr" else "search_n0"),
        "rel-event": "rsvp_n0",
        "rel-stack": (
            "up_n365"
            if name == "post-votes"
            else "badge_n0"
            if name == "user-badge"
            else "post_n0"
        ),
        "rel-trial": ("active_n" if name == "site-success" else "enrollment"),
    }
    feature = preferred[ds]
    a = xt[feature].fillna(-1).to_numpy()
    b = xq[feature].fillna(-1).to_numpy()
    bins = np.unique(np.quantile(a, [0.20, 0.50, 0.80, 0.95]))
    ga = np.searchsorted(bins, a, side="right")
    gb = np.searchsorted(bins, b, side="right")
    pred = np.empty(len(b))
    for j in range(len(bins) + 1):
        rows = np.flatnonzero(ga == j)
        test = gb == j
        if not test.any():
            continue
        # Supplement local representation with a fixed global sample to retain rare
        # labels and extrapolation support.
        extra = np.flatnonzero(ga != j)
        extra = np.random.default_rng(seed + j).choice(
            extra, min(len(extra), max(1200, min(4000, len(rows) // 3))), replace=False
        )
        idx = np.r_[rows, extra]
        p = pfn_predict(
            ds,
            name,
            task,
            xt.iloc[idx],
            yt[idx],
            xq.loc[test],
            "pfnlarge" + ("unit" if "unit" in method else ""),
            seed + j,
        )
        pred[test] = p
    return pred


def leaf_expert(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Route independent queries into learned decision-tree contexts."""
    from sklearn.tree import DecisionTreeRegressor

    from .estimators import select_features

    isunit = "unit" in method
    cls = is_binary(task)
    y = yt / (scales(ds, name, xt) if isunit else 1)
    z = y if cls else np.log1p(y.clip(0))
    cols = select_features(xt, z, cls, 30, seed)
    a = xt[cols].fillna(-1e10).to_numpy()
    b = xq[cols].fillna(-1e10).to_numpy()
    sub = np.random.default_rng(seed).choice(len(a), min(120000, len(a)), replace=False)
    tree = DecisionTreeRegressor(
        max_leaf_nodes=8,
        min_samples_leaf=max(150, len(sub) // 35),
        max_depth=5,
        random_state=seed,
    )
    tree.fit(a[sub], z[sub])
    leaves = tree.apply(a)
    groups = tree.apply(b)
    pred = np.empty(len(b))
    target = "pfnlarge" + ("unit" if isunit else "")
    for node in np.unique(leaves):
        use = groups == node
        if not use.any():
            continue
        rng = np.random.default_rng(seed + int(node))
        idx = np.flatnonzero(leaves == node)
        elsewhere = np.flatnonzero(leaves != node)
        extra = rng.choice(elsewhere, min(2500, len(elsewhere)), replace=False)
        ix = np.r_[idx, extra]
        if cls and len(np.unique(yt[ix])) < 2:
            ix = np.arange(len(yt))
        pred[use] = pfn_predict(
            ds, name, task, xt.iloc[ix], yt[ix], xq.loc[use], target, seed + int(node)
        )
    return pred
