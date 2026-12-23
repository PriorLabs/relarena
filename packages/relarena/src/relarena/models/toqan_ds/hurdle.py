"""Deterministic target profiling and Bayes-optimal hurdle scoring for regression.

For non-negative zero-inflated regression targets (`Y >= 0`, `P(Y = 0) > 0`),
let `p(x) = P(Y > 0 | X = x)` and let `Q_+(q | x)` denote the conditional
quantile function of `Y | (Y > 0, X = x)`. Under L1 / MAE loss, the exact
Bayes-optimal point prediction is the unconditional median:

- `0` when `p(x) <= 0.5`,
- `Q_+((p(x) - 0.5) / p(x) | x)` when `p(x) > 0.5`.

Quantiles are equivariant under strictly increasing transforms such as
`log1p(y)`, so conditional quantiles predicted in log-space invert cleanly back
to the original scale via `expm1`.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

DEFAULT_HURDLE_MIN_ZERO_RATE = 0.05
DEFAULT_LOG_MAX_RATIO = 20.0
DEFAULT_LOG_MIN_SKEW = 2.0


@dataclass(frozen=True)
class TargetProfile:
    """Train-only summary of a regression target's support and tail skew."""

    n_valid: int
    min_val: float
    max_val: float
    zero_rate: float
    is_nonneg: bool
    is_zero_inflated: bool
    is_heavy_tailed: bool
    pos_skew: float


def profile_regression_target(
    y_train: np.ndarray,
    *,
    min_zero_rate: float = DEFAULT_HURDLE_MIN_ZERO_RATE,
    log_max_ratio: float = DEFAULT_LOG_MAX_RATIO,
    log_min_skew: float = DEFAULT_LOG_MIN_SKEW,
) -> TargetProfile:
    """Inspect `y_train` strictly on training labels for zero-inflation and skew."""
    arr = np.asarray(y_train, dtype=np.float64)
    fin = arr[np.isfinite(arr)]
    if len(fin) == 0:
        return TargetProfile(
            n_valid=0,
            min_val=0.0,
            max_val=0.0,
            zero_rate=0.0,
            is_nonneg=False,
            is_zero_inflated=False,
            is_heavy_tailed=False,
            pos_skew=0.0,
        )

    min_val = float(np.min(fin))
    max_val = float(np.max(fin))
    is_nonneg = bool(min_val >= 0.0)
    zero_rate = float(np.mean(fin == 0.0)) if is_nonneg else 0.0
    is_zero_inflated = bool(
        is_nonneg and zero_rate >= min_zero_rate and zero_rate < 0.999
    )

    pos = fin[fin > 0.0] if is_nonneg else fin
    pos_skew = 0.0
    is_heavy_tailed = False
    if is_nonneg and len(pos) >= 20:
        med = float(np.median(pos))
        std = float(np.std(pos))
        if std > 1e-12:
            centered = pos - float(np.mean(pos))
            pos_skew = float(np.mean(centered**3) / (std**3))
        ratio = max_val / max(med, 1e-9)
        is_heavy_tailed = bool(
            max_val > 1.0 + 1e-9
            and (ratio >= log_max_ratio or pos_skew >= log_min_skew)
        )

    return TargetProfile(
        n_valid=int(len(fin)),
        min_val=min_val,
        max_val=max_val,
        zero_rate=zero_rate,
        is_nonneg=is_nonneg,
        is_zero_inflated=is_zero_inflated,
        is_heavy_tailed=is_heavy_tailed,
        pos_skew=pos_skew,
    )


def select_deterministic_regression_head(
    y_fit: np.ndarray,
    *,
    enable_hurdle: bool = True,
    enable_log1p: bool = True,
    min_positive_rows: int = 50,
) -> tuple[str, float | None]:
    """Select one deterministic regression head and lower clip from `y_fit` alone.

    Uses no internal validation holdout and no blending. Returns
    `(head_name, clip_min)` where `head_name` is one of `"hurdle_log1p"`,
    `"hurdle_raw"`, `"direct_log1p"`, or `"direct_raw"`, and `clip_min` is
    `0.0` for non-negative targets or `None` otherwise.
    """
    prof = profile_regression_target(y_fit)
    clip_min: float | None = 0.0 if prof.is_nonneg else None
    arr = np.asarray(y_fit, dtype=np.float64)
    n_pos = int(np.sum(np.isfinite(arr) & (arr > 0.0)))

    if enable_hurdle and prof.is_zero_inflated and n_pos >= int(min_positive_rows):
        if enable_log1p and prof.is_heavy_tailed:
            return "hurdle_log1p", clip_min
        return "hurdle_raw", clip_min
    if enable_log1p and prof.is_nonneg and prof.is_heavy_tailed:
        return "direct_log1p", clip_min
    return "direct_raw", clip_min


def default_quantile_grid(n_quantiles: int = 999) -> np.ndarray:
    """Return the uniform quantile grid `[1 / (Q + 1), ..., Q / (Q + 1)]`."""
    return np.arange(1, int(n_quantiles) + 1, dtype=np.float64) / float(
        int(n_quantiles) + 1
    )


def interpolate_quantiles_per_row(
    quantiles: np.ndarray,
    target_q: np.ndarray,
    q_grid: np.ndarray | None = None,
) -> np.ndarray:
    """Evaluate per-row conditional quantile `Q(target_q[i] | x_i)` linearly."""
    q_mat = np.asarray(quantiles, dtype=np.float64)
    if q_mat.ndim != 2 or q_mat.shape[1] == 0:
        raise ValueError(
            f"Expected 2D quantiles array (N, M) with M >= 1, got shape {q_mat.shape}."
        )
    n_rows, n_cols = q_mat.shape
    tq = np.asarray(target_q, dtype=np.float64)
    if tq.shape != (n_rows,):
        raise ValueError(
            f"target_q shape {tq.shape} does not match quantiles rows ({n_rows},)."
        )

    grid = (
        default_quantile_grid(n_cols)
        if q_grid is None
        else np.asarray(q_grid, dtype=np.float64)
    )
    if grid.shape != (n_cols,):
        raise ValueError(
            f"q_grid shape {grid.shape} does not match quantiles columns ({n_cols},)."
        )

    q_mono = np.maximum.accumulate(q_mat, axis=1)
    q_clamped = np.clip(tq, float(grid[0]), float(grid[-1]))
    if n_cols == 1:
        return q_mono[:, 0].copy()

    hi_idx = np.clip(np.searchsorted(grid, q_clamped, side="left"), 1, n_cols - 1)
    lo_idx = hi_idx - 1

    g_lo = grid[lo_idx]
    g_hi = grid[hi_idx]
    denom = np.maximum(g_hi - g_lo, 1e-12)
    alpha = np.clip((q_clamped - g_lo) / denom, 0.0, 1.0)

    row_idx = np.arange(n_rows)
    v_lo = q_mono[row_idx, lo_idx]
    v_hi = q_mono[row_idx, hi_idx]
    return v_lo + alpha * (v_hi - v_lo)


def hurdle_mae_from_quantiles(
    p_pos: np.ndarray,
    cond_quantiles: np.ndarray,
    *,
    q_grid: np.ndarray | None = None,
    prob_threshold: float = 0.5,
    clip_min: float | None = 0.0,
    clip_max: float | None = None,
) -> np.ndarray:
    """Compute exact L1/MAE Bayes-optimal hurdle predictions from quantiles."""
    p = np.clip(np.asarray(p_pos, dtype=np.float64), 0.0, 1.0)
    q_mat = np.asarray(cond_quantiles, dtype=np.float64)
    if len(p) != q_mat.shape[0]:
        raise ValueError(
            f"p_pos length {len(p)} != cond_quantiles rows {q_mat.shape[0]}."
        )

    out = np.zeros(len(p), dtype=np.float64)
    active = p > prob_threshold
    if np.any(active):
        q_star = (p[active] - prob_threshold) / np.maximum(p[active], 1e-12)
        out[active] = interpolate_quantiles_per_row(
            q_mat[active], q_star, q_grid=q_grid
        )

    if clip_min is not None:
        out = np.maximum(out, float(clip_min))
    if clip_max is not None:
        out = np.minimum(out, float(clip_max))
    return out


def invert_log1p_quantiles(
    log_quantiles: np.ndarray, *, clip_min: float = 0.0
) -> np.ndarray:
    """Monotonically invert `log1p`-space quantiles back to raw target scale."""
    safe = np.clip(np.asarray(log_quantiles, dtype=np.float64), -20.0, 40.0)
    return np.maximum(np.expm1(safe), float(clip_min))
