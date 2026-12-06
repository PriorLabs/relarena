"""Select validation ensembles and apply their frozen calibration."""

from __future__ import annotations

from typing import TypedDict

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.special import expit, logit
from sklearn.metrics import roc_auc_score

from .estimators import is_binary


class Recipe(TypedDict):
    """Weights, output support and logit calibration fixed on validation."""

    binary: bool
    weights: dict[str, float]
    rule: str
    calibration: dict[str, list[float]]


def transform_reg(name: str, p: np.ndarray, rule: str, units: np.ndarray) -> np.ndarray:
    """Constrain a prediction to the target support selected during validation."""
    p = np.maximum(0, p)
    if rule == "integer":
        return np.floor(p + 0.5)
    if rule == "units":
        return np.floor(p / units + 0.5) * units
    if rule == "sparse":
        return np.where(p < 0.45, 0, p)
    if rule == "half":
        return np.where(p > 0.5, 1.0, 0.0)
    if rule.startswith("ramp"):
        scale = float(rule[4:])
        return ((p - 0.5) * scale + 0.5).clip(0, 1)
    return p


def rules_for(ds: str, name: str) -> list[str]:
    """List admissible output transformations for the task's units."""
    if name in ("post-votes", "user-attendance", "study-adverse"):
        return ["raw", "integer", "sparse"]
    if name in ("item-ltv", "item-sales"):
        return ["raw", "units"]
    if name == "site-success":
        return ["raw", "ramp1.5", "ramp2.5", "ramp5", "half"]
    return ["raw"]


def units_for(ds: str, name: str, x: pd.DataFrame) -> np.ndarray:
    """Return each article's monetary unit for count-based predictions."""
    if name in ("item-sales", "item-ltv"):
        from .estimators import scales

        return scales(ds, name, x)
    return np.ones(len(x))


def prepare_binary(pred: np.ndarray, fit: np.ndarray) -> tuple[np.ndarray, list[float]]:
    """Fit a log-odds location and scale on the supplied validation indices."""
    p = logit(np.clip(pred, 1e-6, 1 - 1e-6))
    loc = np.median(p[fit])
    lo, hi = np.quantile(p[fit], [0.15, 0.85])
    scale = max(0.20, (hi - lo) / 2)
    return (p - loc) / scale, [float(loc), float(scale)]


def apply_recipe(
    ds: str, name: str, recipe: Recipe, preds: dict[str, np.ndarray], units: np.ndarray
) -> np.ndarray:
    """Apply frozen ensemble weights, calibration and output transformation."""
    pieces = []
    for key, weight in recipe["weights"].items():
        x = preds[key]
        if recipe["binary"]:
            a, b = recipe["calibration"][key]
            x = (logit(np.clip(x, 1e-6, 1 - 1e-6)) - a) / b
        pieces.append(weight * x)
    p = np.sum(pieces, axis=0)
    return (
        expit(p) if recipe["binary"] else transform_reg(name, p, recipe["rule"], units)
    )


def choose(
    ds: str,
    name: str,
    task: EntityTask,
    allpred: dict[str, np.ndarray],
    y: np.ndarray,
    fit: np.ndarray,
    units: np.ndarray,
    seed: int,
) -> Recipe:
    """Select a sparse convex blend using the task's primary validation metric."""
    rng = np.random.default_rng(seed)
    ix = np.where(fit)[0]
    idx = np.sort(rng.choice(ix, min(60000, len(ix)), replace=False))
    v = y[idx]
    u = units[idx]
    binary = is_binary(task)
    # Model comparisons optimize the benchmark's primary metric; cap candidates for
    # blend searches.
    raw = {}
    sc = {}
    cal = {}
    rules = ["raw"] if binary else rules_for(ds, name)

    def loss(p: np.ndarray) -> float:
        return 1.0 - roc_auc_score(v, p) if binary else float(np.mean(np.abs(v - p)))

    def evalp(p: np.ndarray, r: str) -> float:
        return loss(p if binary else transform_reg(name, p, r, u))

    for key, p in allpred.items():
        if binary:
            z, cal[key] = prepare_binary(p, idx)
            raw[key] = z[idx]
        else:
            raw[key] = p[idx]
        best = min((evalp(raw[key], r), r) for r in rules)
        sc[key] = best
    ordered = sorted(sc, key=sc.get)
    short = []
    for key in ordered:
        # Avoid duplicates arising when a model's optional unit transformation is an
        # identity.
        if any(np.allclose(raw[key], raw[k], rtol=1e-6, atol=1e-8) for k in short):
            continue
        short.append(key)
        if len(short) >= 12:
            break
    first = short[0]
    best, rule = sc[first]
    scores = raw[first]
    weights = {first: 1.0}
    min_delta = 0.00015 if binary else max(0.0000001, best * 0.00015)
    for step in range(3):
        trial = (best, None, None, None)
        for k in short:
            if k in weights:
                continue
            for w in (0.2, 0.4, 0.6):
                combined = (1 - w) * scores + w * raw[k]
                for r in rules:
                    obj = evalp(combined, r)
                    if obj < trial[0]:
                        trial = (obj, k, w, r)
        if trial[1] is None or trial[0] > best - min_delta:
            break
        best, k, w, rule = trial
        weights = {j: (1 - w) * weight for j, weight in weights.items()}
        weights[k] = w
        scores = (1 - w) * scores + w * raw[k]
    return dict(
        binary=binary,
        weights=weights,
        rule=rule,
        calibration={k: cal[k] for k in weights} if binary else {},
    )


def validated_recipe(
    dataset: str,
    name: str,
    task: EntityTask,
    validation: pd.DataFrame,
    predictions: dict[str, np.ndarray],
    units: np.ndarray,
    seed: int,
) -> Recipe:
    # DuckDB may emit the same labeled examples in a different order between exports.
    """Canonicalize validation examples before fitting the ensemble recipe."""
    order = np.lexsort(
        (
            validation[task.entity_col].to_numpy(dtype="int64"),
            validation[task.time_col].to_numpy(),
        )
    )
    y = validation[task.target_col].to_numpy(dtype=float)[order]
    p = {key: predictions[key][order] for key in sorted(predictions)}
    return choose(
        dataset, name, task, p, y, np.ones(len(y), dtype=bool), units[order], seed
    )
