"""Average independently sampled TabPFN training contexts."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.special import expit, logit

from .estimators import is_binary, pfn_predict


def bagged(
    ds: str,
    name: str,
    task: EntityTask,
    xt: pd.DataFrame,
    yt: np.ndarray,
    xq: pd.DataFrame,
    method: str,
    seed: int,
) -> np.ndarray:
    """Average three independently drawn and ranked fitting contexts."""
    result = []
    for offset in (0, 43, 137):
        m = "pfnlarge" + ("unit" if "unit" in method else "")
        if "balanced" in method:
            from .case_control import balanced_context

            y = balanced_context(ds, name, task, xt, yt, xq, "balanced", seed + offset)
        else:
            y = pfn_predict(ds, name, task, xt, yt, xq, m, seed + offset)
        result.append(y)
    arr = np.stack(result)
    return (
        expit(np.mean(logit(arr.clip(1e-6, 1 - 1e-6)), axis=0))
        if is_binary(task)
        else np.mean(arr, axis=0)
    )
