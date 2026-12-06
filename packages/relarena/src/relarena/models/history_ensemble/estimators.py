"""Validation candidates with pointwise prediction and training-only preprocessing."""

from __future__ import annotations

import gc

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from sklearn.metrics import mean_absolute_error, roc_auc_score


def is_binary(task: EntityTask) -> bool:
    """Identify the benchmark's binary classification target."""
    return task.task_type.name == "BINARY_CLASSIFICATION"


def score(task: EntityTask, y: np.ndarray, p: np.ndarray) -> float:
    """Compute ROC AUC or mean absolute error in benchmark units."""
    return float(roc_auc_score(y, p) if is_binary(task) else mean_absolute_error(y, p))


def scales(ds: str, name: str, X: pd.DataFrame) -> np.ndarray:
    """Return observed unit prices or enrollment for target normalization."""
    if ds == "rel-amazon" and name == "item-ltv":
        return X.price.fillna(0).to_numpy().clip(0.001)
    if ds == "rel-hm" and name == "item-sales":
        return (
            X.sales_price_m7.fillna(X.sales_price_last)
            .fillna(0.025)
            .to_numpy()
            .clip(0.001)
        )
    if ds == "rel-trial" and name == "study-adverse":
        return X.enrollment.fillna(50).to_numpy().clip(1)
    return np.ones(len(X))


def preprocess(ds: str, name: str, X: pd.DataFrame, method: str) -> pd.DataFrame:
    """Select the historical fields supported by this estimator variant."""
    cols = list(X)
    if ds == "rel-f1" and method not in ("catid", "pfnid"):
        cols = [
            c for c in cols if c not in ("entity_id", "id", "year", "cat_nationality")
        ]
    return X[cols]


def cat_predict(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Fit CatBoost on eligible rows and predict probabilities or quantiles."""
    from catboost import CatBoostClassifier, CatBoostRegressor

    cls = is_binary(task)
    scale = method in ("unit", "unitlog", "unitdeep")
    mult = scales(ds, name, xq) if scale else 1
    y = yt / scales(ds, name, xt) if scale else yt
    log = method in ("log", "unitlog") and not cls
    if log:
        y = np.log1p(y.clip(0))
    xt = preprocess(ds, name, xt, method)
    xq = xq[xt.columns]
    depth = {"shallow": 4, "deep": 8, "unitdeep": 8}.get(method, 6)
    iterations = 800 if len(xt) > 20000 else 500
    loss = "Logloss" if cls else ("RMSE" if method == "mean" else "Quantile:alpha=0.5")
    kwargs = dict(
        iterations=iterations,
        depth=depth,
        learning_rate=0.055,
        l2_leaf_reg=6,
        random_seed=seed,
        thread_count=4,
        verbose=False,
        allow_writing_files=False,
        loss_function=loss,
    )
    # Use CPU on small matrices; GPU CatBoost needs substantially more data to amortize
    # initialization.
    if len(xt) > 100000:
        kwargs.update(task_type="GPU", devices="0", border_count=128, gpu_ram_part=0.35)
    model = (CatBoostClassifier if cls else CatBoostRegressor)(**kwargs)
    model.fit(xt, y)
    pred = model.predict_proba(xq)[:, 1] if cls else model.predict(xq)
    if log:
        pred = np.expm1(pred)
    return np.clip(pred * mult, 0, None) if not cls else pred


def lgb_predict(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Fit a boosted classifier or conditional-median regressor."""
    from lightgbm import LGBMClassifier, LGBMRegressor

    cls = is_binary(task)
    unit = method == "lgbunit"
    y = yt / scales(ds, name, xt) if unit else yt
    xt = preprocess(ds, name, xt, method)
    xq = xq[xt.columns]
    pars = dict(
        n_estimators=650,
        num_leaves=28,
        min_child_samples=80 if len(xt) > 15000 else 40,
        learning_rate=0.04,
        verbosity=-1,
        random_state=seed,
        n_jobs=4,
        colsample_bytree=0.85,
        reg_lambda=4,
    )
    m = (
        LGBMClassifier(**pars)
        if cls
        else LGBMRegressor(objective="quantile", alpha=0.5, **pars)
    )
    m.fit(xt.to_numpy(), y)
    p = m.predict_proba(xq.to_numpy())[:, 1] if cls else m.predict(xq.to_numpy())
    return p * (scales(ds, name, xq) if unit else 1)


def select_features(
    xt: pd.DataFrame, y: np.ndarray, cls: bool, k: int, seed: int
) -> list[str]:
    """Rank features on labeled training rows and remove near-duplicates."""
    from lightgbm import LGBMClassifier, LGBMRegressor

    rng = np.random.default_rng(seed)
    ix = rng.choice(len(y), min(50000, len(y)), replace=False)
    x = xt.iloc[ix]
    yy = y[ix]
    params = dict(
        n_estimators=125,
        learning_rate=0.075,
        num_leaves=18,
        min_child_samples=30,
        verbosity=-1,
        n_jobs=4,
        random_state=seed,
        importance_type="gain",
    )
    m = (
        LGBMClassifier(**params)
        if cls
        else LGBMRegressor(objective="quantile", alpha=0.5, **params)
    )
    m.fit(x.to_numpy(), yy)
    order = np.argsort(-m.feature_importances_, kind="stable")
    # Use only training rows to estimate redundancy and remove constant features.
    corr = (
        x.iloc[: min(len(x), 8000)]
        .corr(method="spearman", min_periods=15)
        .abs()
        .fillna(0)
        .to_numpy()
    )
    valid = x.nunique(dropna=False).to_numpy() > 1
    picks = []
    for i in order:
        if valid[i] and not any(corr[i, j] > 0.985 for j in picks):
            picks.append(i)
        if len(picks) >= k:
            break
    return list(xt.columns[picks])


def pfn_predict(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Fit a bounded TabPFN context and predict queries from its cached state."""
    import torch
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    cls = is_binary(task)
    unit = "unit" in method
    size = 98304 if "wide" in method else (32768 if "large" in method else 12288)
    mult = scales(ds, name, xq) if unit else 1
    y = yt / scales(ds, name, xt) if unit else yt
    xt = preprocess(ds, name, xt, method)
    cols = select_features(xt, y, cls, 96 if "wide" in method else 64, seed)
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(y), min(len(y), size), replace=False)
    x = xt[cols].to_numpy(dtype="float32")[ix]
    y = y[ix]
    transformed = (not cls) and np.min(y) >= 0
    if transformed:
        y = np.log1p(y)
    from .backend import checkpoint, inference_options

    fast = "fast" in method
    path = checkpoint(fast)
    n_estim = 2 if fast else 4
    kwargs = dict(
        model_path=path,
        n_estimators=n_estim,
        fit_mode="fit_with_cache",
        device="cuda",
        random_state=seed,
        n_preprocessing_jobs=2,
        inference_config=inference_options(),
    )
    model = (TabPFNClassifier if cls else TabPFNRegressor)(**kwargs)
    model.fit(x, y)
    from .backend import predict_blocks

    V = xq[cols].to_numpy(dtype="float32")
    p = predict_blocks(model, V, x[0], len(x), binary=cls)
    if cls:
        p = p[:, 1]
    del model
    gc.collect()
    torch.cuda.empty_cache()
    if transformed:
        p = np.maximum(0, np.expm1(p))
    return p * mult


def heuristics(ds: str, name: str, x: pd.DataFrame) -> dict[str, np.ndarray]:
    """Compute candidate domain priors from an entity's own feature values."""
    from scipy.stats import poisson

    out = {}
    n = len(x)
    if ds == "rel-amazon":
        a = x.reviews_n91.to_numpy()
        b = x.reviews_n365.to_numpy()
        age = x.reviews_age.to_numpy()
        a60 = x.reviews_n60.to_numpy()
        a28 = x.reviews_n28.to_numpy()
        for w in (0.3, 0.65, 0.9):
            rate = w * (0.5 * a + 0.35 * a60 * 91 / 60 + 0.15 * a28 * 91 / 28) + (
                1 - w
            ) * (b + 0.4) / (1 + np.minimum(np.nan_to_num(age), 365) / 91)
            if name == "item-ltv":
                rate = np.maximum(rate, 1e-4)
                q = poisson.ppf(0.5 * (1 + np.exp(-rate)), rate)
                out[f"poisson{w}"] = np.maximum(q, 1) * x.price.fillna(0).to_numpy()
            if "churn" in name:
                out[f"rate{w}"] = np.exp(-np.nan_to_num(rate, nan=0))
    elif ds == "rel-hm" and name == "item-sales":
        unit = scales(ds, name, x)
        r = x.sales_n7.to_numpy()
        prev = x.sales_n14.to_numpy() - r
        for w in (0.5, 0.8, 1.0):
            rate = (w * r + (1 - w) * prev) * 0.94
            out[f"poisson{w}"] = poisson.ppf(0.5, rate) * unit
        out["zero"] = np.zeros(n)
    elif ds == "rel-stack" and name == "post-votes":
        for w in (0.3, 0.65, 0.9):
            rate = w * x.up_n91.to_numpy() + (1 - w) * x.up_n365.to_numpy() / 4
            out[f"rate{w}"] = poisson.ppf(0.5, rate * 0.9)
        out["zero"] = np.zeros(n)
    elif ds == "rel-f1":
        fill = {"driver-position": 11, "driver-dnf": 0.55, "driver-top3": 0.12}[name]
        if name == "driver-position":
            keys = ["last16_finish", "last32_grid", "team_finish_m365"]
            direct = 1
        elif name == "driver-dnf":
            keys = ["last16_dnf", "team_dnf_m365", "last32_dnf"]
            direct = 1
        else:
            keys = ["last16_top3", "qual_top3_m365", "team_top3_m365"]
            direct = 1
        for idx, key in enumerate(keys):
            out["prior" + str(idx)] = x[key].fillna(fill).to_numpy() * direct
    elif ds == "rel-event":
        if name == "user-attendance":
            out["zero"] = np.zeros(n)
            out["weekly"] = np.round(
                0.3 * x.yes_n7.fillna(0) + 0.7 * x.yes_n28.fillna(0) / 4
            )
        if name == "user-repeat":
            out["repeatprior"] = (x.yes_n28 + 0.5) / (x.rsvp_n28 + 2)
        if name == "user-ignore":
            out["inviteprior"] = 1 - np.exp(-(x.invited_n28 + 0.5) / 8)
    elif ds == "rel-trial" and name == "site-success":
        v = x.site_report_success_m0.fillna(0.40)
        cnt = x.site_report_n0
        p = (v * cnt + 0.4 * 3) / (cnt + 3)
        out["sitehistorical"] = np.clip((p - 0.20) / 0.6, 0, 1)
    if name in ("user-ltv", "study-adverse"):
        out["zero"] = np.zeros(n)
    return {k: np.asarray(p, dtype=float) for k, p in out.items()}


def predict_candidate(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int = 0,
) -> np.ndarray:
    """Execute one named estimator or historical rule."""
    if method.startswith("bag"):
        from .bagging import bagged

        return bagged(ds, name, task, xt, yt, xq, method, seed)
    if method == "balanced":
        from .case_control import balanced_context

        return balanced_context(ds, name, task, xt, yt, xq, method, seed)
    if method.startswith("leaf"):
        from .experts import leaf_expert

        return leaf_expert(ds, name, task, xt, yt, xq, method, seed)
    if method == "hurdle":
        from .hurdle import hurdle_predict

        return hurdle_predict(ds, name, task, xt, yt, xq, method, seed)
    if method == "discrete":
        from .hurdle import discrete_predict

        return discrete_predict(ds, name, task, xt, yt, xq, method, seed)
    if method.startswith("race_"):
        from .race_prior import race_priors

        return race_priors(name, xq)[method[5:]]
    if method.startswith(("categorical", "entitycat")):
        from .experts import categorical_tree

        return categorical_tree(ds, name, task, xt, yt, xq, method, seed)
    if method.startswith("expert"):
        from .experts import context_expert

        return context_expert(ds, name, task, xt, yt, xq, method, seed)
    if method.startswith("ordinal"):
        from .distributions import ordinal

        return ordinal(ds, name, task, xt, yt, xq, method, seed)
    if method.startswith("pfn"):
        return pfn_predict(ds, name, task, xt, yt, xq, method, seed)
    if method.startswith("lgb"):
        return lgb_predict(ds, name, task, xt, yt, xq, method, seed)
    if method.startswith("h_"):
        return heuristics(ds, name, xq)[method[2:]]
    return cat_predict(ds, name, task, xt, yt, xq, method, seed)
