"""Conditional count and quantile predictors for zero-heavy task targets."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.stats import nbinom

from .estimators import scales


def count_unit(ds: str, name: str, X: pd.DataFrame) -> np.ndarray:
    """Look up the unit price used to model a count-valued target."""
    if ds == "rel-amazon" and name == "item-ltv":
        return scales(ds, name, X)
    if ds == "rel-hm" and name == "item-sales":
        return scales(ds, name, X)
    return np.ones(len(X))


def ordinal(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Estimate the conditional median from binary threshold probabilities."""
    from lightgbm import LGBMClassifier

    sx = count_unit(ds, name, xt)
    sq = count_unit(ds, name, xq)
    y = yt / sx
    integer = name in (
        "post-votes",
        "user-attendance",
        "item-sales",
        "item-ltv",
        "study-adverse",
        "driver-position",
    )
    if integer:
        levels = np.array(
            [
                0.5,
                1.5,
                2.5,
                3.5,
                4.5,
                5.5,
                7.5,
                9.5,
                12.5,
                15.5,
                20.5,
                28.5,
                40.5,
                60.5,
                85.5,
                125.5,
                190.5,
                300.5,
                500.5,
                1000.5,
            ]
        )
        levels = levels[levels < np.max(y)]
    elif name == "site-success":
        levels = np.array(
            [
                0.001,
                0.13,
                0.21,
                0.26,
                0.34,
                0.45,
                0.51,
                0.61,
                0.68,
                0.76,
                0.81,
                0.90,
                0.999,
            ]
        )
    else:
        positive = y[y > 0]
        levels = np.unique(
            np.r_[
                max(np.min(positive) * 0.001, 1e-8),
                np.quantile(
                    positive,
                    [
                        0.01,
                        0.03,
                        0.08,
                        0.15,
                        0.25,
                        0.35,
                        0.45,
                        0.55,
                        0.65,
                        0.76,
                        0.85,
                        0.92,
                        0.975,
                    ],
                ),
            ]
        )
        levels = levels[levels < np.max(y)]
    X = xt.to_numpy()
    V = xq.to_numpy()
    P = []
    use = []
    for i, lev in enumerate(levels):
        binary = y > lev
        ones = binary.sum()
        if ones < 30 or len(y) - ones < 30:
            continue
        model = LGBMClassifier(
            n_estimators=275,
            learning_rate=0.04,
            num_leaves=28,
            min_child_samples=80,
            subsample=0.9,
            subsample_freq=1,
            colsample_bytree=0.85,
            reg_lambda=7,
            random_state=seed,
            n_jobs=4,
            verbosity=-1,
        )
        model.fit(X, binary.astype(int))
        P.append(model.predict_proba(V)[:, 1])
        use.append(lev)
    if not P:
        return np.full(len(V), np.median(y)) * sq
    P = np.minimum.accumulate(np.stack(P, axis=1), axis=1)
    use = np.array(use)
    hit = (P >= 0.5).sum(axis=1)
    h = np.arange(len(V))
    lo = np.maximum(hit - 1, 0)
    hi = np.minimum(hit, len(use) - 1)
    p1 = P[h, lo]
    p2 = P[h, hi]
    result = use[lo] + (use[hi] - use[lo]) * (p1 - 0.5) / np.maximum(p1 - p2, 1e-6)
    result[hit == 0] = 0 if y.min() == 0 else min(np.median(y[y <= use[0]]), use[0])
    result[hit == len(use)] = use[-1]
    if integer:
        result = np.floor(result + 0.5)
    if name == "site-success":
        result = np.where(hit == len(use), 1, result)
    return result * sq


def poisson_predict(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Fit a count rate and obtain its negative-binomial median."""
    from lightgbm import LGBMRegressor

    sx = count_unit(ds, name, xt)
    sq = count_unit(ds, name, xq)
    y = (yt / sx).clip(0)
    bound = np.quantile(y, 0.9999)
    y = y.clip(max=max(5, bound))
    conditional = name == "item-ltv"
    y = (y - 1).clip(0) if conditional else y
    model = LGBMRegressor(
        objective="poisson",
        n_estimators=500,
        learning_rate=0.045,
        num_leaves=32,
        min_child_samples=100,
        random_state=seed,
        reg_lambda=7,
        colsample_bytree=0.9,
        n_jobs=4,
        verbosity=-1,
    )
    model.fit(xt.to_numpy(), y)
    mu = model.predict(xq.to_numpy()).clip(min=1e-8)
    size = 2 if method == "nb2" else (6 if method == "nb6" else 1e5)
    med = nbinom.ppf(0.5, size, size / (mu + size))
    return (med + conditional) * sq
