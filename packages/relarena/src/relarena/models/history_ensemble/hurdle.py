"""Two-part and discretized conditional distributions optimized for absolute error."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from relbench.base import EntityTask

if TYPE_CHECKING:
    from tabpfn import TabPFNClassifier, TabPFNRegressor


import gc

from .backend import predict_blocks
from .estimators import scales, select_features


def pfn_model(cls: bool, seed: int) -> TabPFNClassifier | TabPFNRegressor:
    """Construct the appropriate TabPFN backend with context-only attention."""
    from tabpfn import TabPFNClassifier, TabPFNRegressor

    from .backend import checkpoint, inference_options

    path = checkpoint()
    return (TabPFNClassifier if cls else TabPFNRegressor)(
        model_path=path,
        n_estimators=4,
        fit_mode="fit_with_cache",
        device="cuda",
        random_state=seed,
        n_preprocessing_jobs=2,
        inference_config=inference_options(),
    )


def pfn_probs(
    T: np.ndarray, y: np.ndarray, V: np.ndarray, n: int, seed: int
) -> tuple[np.ndarray, np.ndarray]:
    """Estimate conditional class probabilities from a bounded fit context."""
    rng = np.random.default_rng(seed)
    ix = rng.choice(len(y), min(n, len(y)), replace=False)
    m = pfn_model(True, seed)
    m.fit(T[ix], y[ix])
    ans = predict_blocks(m, V, T[ix[0]], len(ix), binary=True)
    classes = m.classes_
    del m
    gc.collect()
    return ans, classes


def hurdle_predict(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Estimate the median of a target with a point mass and a positive tail."""
    import torch
    from lightgbm import LGBMClassifier

    unit = name in ("item-ltv", "item-sales", "study-adverse")
    ut = scales(ds, name, xt) if unit else 1
    uq = scales(ds, name, xq) if unit else 1
    baseline = 1 if name == "item-ltv" else 0
    y = np.maximum(0, yt / ut - baseline)
    positive = y > 1e-5
    cols = select_features(xt, y, False, 75, seed)
    T = xt[cols].to_numpy(dtype="float32")
    V = xq[cols].to_numpy(dtype="float32")
    ntrain = 32768
    rng = np.random.default_rng(seed)
    if len(np.unique(positive)) < 2:
        probs = np.ones(len(V))
    else:
        m = LGBMClassifier(
            n_estimators=450,
            num_leaves=28,
            min_child_samples=65,
            learning_rate=0.045,
            reg_lambda=6,
            verbosity=-1,
            n_jobs=4,
            random_state=seed,
        )
        m.fit(xt.to_numpy(), positive.astype(int))
        gb = m.predict_proba(xq.to_numpy())[:, 1]
        pred, classes = pfn_probs(T, positive.astype(int), V, ntrain, seed)
        probs = 0.60 * pred[:, np.where(classes == 1)[0][0]] + 0.40 * gb
    if name == "site-success":
        c = np.where(yt < 1e-6, 0, np.where(yt > 1 - 1e-6, 2, 1))
        pr, cl = pfn_probs(T, c, V, ntrain, seed)
        p0 = pr[:, np.where(cl == 0)[0][0]]
        p1 = pr[:, np.where(cl == 2)[0][0]]
        positive = c == 1
        left = 0.5 - p0
        quant = left / np.maximum(1 - p0 - p1, 1e-8)
        active = (p0 < 0.5) & (p1 < 0.5)
        out = np.where(p1 >= 0.5, 1.0, 0.0)
        gv = np.array([0.05, 0.15, 0.25, 0.35, 0.5, 0.65, 0.75, 0.85, 0.95])
    else:
        quant = 1 - 0.5 / np.maximum(probs, 1e-7)
        active = quant > 0
        out = np.zeros(len(V))
        gv = np.array([0.01, 0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5])
    iy = np.flatnonzero(positive)
    iy = rng.choice(iy, min(ntrain, len(iy)), replace=False)
    sel = np.flatnonzero(active)
    if len(sel) and len(iy) > 20:
        mr = pfn_model(False, seed)
        mr.fit(T[iy], np.log1p(y[iy]))
        quantile_matrix = predict_blocks(
            mr, V[sel], T[iy[0]], len(iy), quantiles=gv.tolist()
        )
        lo = (np.searchsorted(gv, quant[sel], side="right") - 1).clip(0, len(gv) - 2)
        mix = ((quant[sel] - gv[lo]) / (gv[lo + 1] - gv[lo])).clip(0, 1)
        rows = np.arange(len(sel))
        out[sel] = np.expm1(
            quantile_matrix[rows, lo] * (1 - mix) + quantile_matrix[rows, lo + 1] * mix
        )
        del mr
        torch.cuda.empty_cache()
    if name in ("user-attendance", "post-votes", "item-ltv", "item-sales"):
        out = np.floor(out + 0.5)
    return (out + baseline) * uq


def discrete_predict(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Estimate a conditional median from an ordinal class distribution."""
    import torch

    if name in ("item-ltv", "item-sales"):
        st = scales(ds, name, xt)
        sq = scales(ds, name, xq)
    else:
        st = 1
        sq = 1
    y = yt / st
    if name == "site-success":
        edges = np.array([0.00001, 0.2, 0.335, 0.45, 0.55, 0.665, 0.8, 0.99999])
    elif name in (
        "post-votes",
        "user-attendance",
        "item-ltv",
        "item-sales",
        "study-adverse",
    ):
        edges = np.array([0.5, 1.5, 2.5, 3.5, 5.5, 8.5, 15.5, 30.5, 80.5])
    else:
        edges = np.unique(
            np.r_[
                0.00001, np.quantile(y[y > 0], [0.1, 0.2, 0.33, 0.5, 0.65, 0.8, 0.95])
            ]
        )
    levels = np.searchsorted(edges, y)
    cnt = np.bincount(levels, minlength=len(edges) + 1)
    keep = cnt >= max(10, len(y) * 0.0001)
    mapping = np.array(
        [
            np.where(keep)[0][np.argmin(np.abs(np.where(keep)[0] - j))]
            for j in range(len(keep))
        ]
    )
    levels = mapping[levels]
    cl, c = np.unique(levels, return_inverse=True)
    count = np.bincount(c)
    prior = count / count.sum()
    centers = np.array([np.median(y[c == j]) for j in range(len(cl))])
    ix = np.arange(len(y))
    rng = np.random.default_rng(seed)
    if len(y) > 50000:
        # Sample per class, retain the exact sampling probabilities for posterior
        # correction.
        target = 0.45 * prior + 0.55 * np.sqrt(prior) / np.sqrt(prior).sum()
        draw = np.minimum(count, np.ceil(50000 * target).astype(int))
        ix = np.concatenate(
            [
                rng.choice(np.flatnonzero(c == j), a, replace=False)
                for j, a in enumerate(draw)
            ]
        )
        rng.shuffle(ix)
    cols = select_features(xt, y, False, 72, seed)
    T = xt.iloc[ix][cols].to_numpy(dtype="float32")
    V = xq[cols].to_numpy(dtype="float32")
    m = pfn_model(True, seed)
    m.fit(T, c[ix])
    weights = prior / (np.bincount(c[ix], minlength=len(cl)) / len(ix))
    p = predict_blocks(m, V, T[0], len(T), binary=True) * weights[None, :]
    p /= p.sum(axis=1, keepdims=True)
    q = (p.cumsum(axis=1) >= 0.5).argmax(axis=1)
    del m
    gc.collect()
    torch.cuda.empty_cache()
    return centers[q] * sq
