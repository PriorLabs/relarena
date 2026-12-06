"""Enrich rare classes in the labeled TabPFN context and correct the class prior."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.special import expit, logit

from .estimators import pfn_predict


def balanced_context(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Estimate class probabilities in a stratified, prior-corrected context."""
    rng = np.random.default_rng(seed)
    labels = yt.astype(int)
    counts = np.bincount(labels, minlength=2)
    size = min(49152, len(yt))
    minor = int(np.argmin(counts))
    want = min(int(0.38 * size), counts[minor])
    draw = [0, 0]
    draw[minor] = want
    draw[1 - minor] = min(size - want, counts[1 - minor])
    if sum(draw) < size:
        draw[minor] = min(counts[minor], size - draw[1 - minor])
    idx = np.concatenate(
        [
            rng.choice(np.flatnonzero(labels == k), draw[k], replace=False)
            for k in (0, 1)
        ]
    )
    rng.shuffle(idx)
    p = pfn_predict(ds, name, task, xt.iloc[idx], yt[idx], xq, "pfnwide", seed)
    population = (counts[1] + 0.5) / (len(yt) + 1)
    context = (draw[1] + 0.5) / (sum(draw) + 1)
    return expit(logit(p.clip(1e-7, 1 - 1e-7)) + logit(population) - logit(context))
