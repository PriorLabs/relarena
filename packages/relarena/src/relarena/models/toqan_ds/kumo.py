"""Multi-bag / multi-seed Kumo-Tabular-L inference helpers for `toqan-ds-kumo`.

All optional GPU / foundation-model dependencies (`sdm`, `torch`) are imported
lazily inside the execution functions so model discovery works without the
`toqan-ds-kumo` extra installed.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

DEFAULT_RECENCY_SCHEDULE: tuple[float, ...] = (0.0, 0.50, 0.25, 0.75)


@dataclass(frozen=True)
class KumoEnsembleConfig:
    """Configuration for multi-bag / multi-seed `Kumo-Tabular-L` inference.

    Sampling precedence when `len(pool_idx) > context_rows`:
    1. If `balance_imbalanced=True` and binary `y_pool` has minority rate below
       `imbalance_threshold`, 50/50 class-balanced context sampling applies,
       paired with exact Bayes log-odds prior-shift calibration.
    2. Otherwise, if `recency_bag=True` and `timestamps` are supplied, tie-safe
       recency bagging applies according to `recency_schedule`.
    3. Otherwise uniform subsampling without replacement applies.
    """

    num_estimators: int = 16
    n_context_bags: int = 4
    context_rows: int = 100_000
    query_batch_rows: int = 8192
    model_seed: int = 0
    context_seed: int = 1000
    recency_bag: bool = True
    recency_schedule: tuple[float, ...] = DEFAULT_RECENCY_SCHEDULE
    balance_imbalanced: bool = False
    imbalance_threshold: float = 0.15
    target_minority_frac: float = 0.50
    precision: str = "auto"
    use_fp16: bool = True
    size: str = "large"
    device: str = "auto"


def apply_bayes_prior_shift(
    probs: np.ndarray,
    *,
    natural_pos_rate: float,
    context_pos_rate: float,
) -> np.ndarray:
    """Restore calibrated probabilities after class-balanced context sampling."""
    p = np.clip(np.asarray(probs, dtype=np.float64), 1e-6, 1.0 - 1e-6)
    pi_nat = float(np.clip(natural_pos_rate, 1e-6, 1.0 - 1e-6))
    pi_ctx = float(np.clip(context_pos_rate, 1e-6, 1.0 - 1e-6))
    if abs(pi_nat - pi_ctx) <= 1e-9:
        return p
    logit = np.log(p / (1.0 - p))
    shift = np.log((pi_nat * (1.0 - pi_ctx)) / (pi_ctx * (1.0 - pi_nat)))
    return 1.0 / (1.0 + np.exp(-np.clip(logit + shift, -40.0, 40.0)))


def resolve_amp_precision(config: KumoEnsembleConfig, kind: str) -> tuple[bool, str]:
    """Resolve `(amp_enabled, precision_tag)` for binary or regression inference."""
    prec = str(config.precision or "auto").strip().lower()
    if prec == "auto":
        if not config.use_fp16:
            return False, "fp32"
        return True, ("bf16" if kind == "binary" else "fp16")
    if prec in ("bf16", "bfloat16"):
        return True, "bf16"
    if prec in ("fp16", "float16"):
        return True, "fp16"
    return False, "fp32"


def sample_context_indices(
    pool_idx: np.ndarray,
    *,
    max_rows: int,
    bag_idx: int,
    base_seed: int = 1000,
    timestamps: np.ndarray | None = None,
    recency_bag: bool = False,
    recency_schedule: tuple[float, ...] = DEFAULT_RECENCY_SCHEDULE,
    y_pool: np.ndarray | None = None,
    balance_imbalanced: bool = False,
    imbalance_threshold: float = 0.15,
    target_minority_frac: float = 0.50,
) -> np.ndarray:
    """Select deterministic context indices for ensemble bag `bag_idx`."""
    pool = np.asarray(pool_idx, dtype=np.int64)
    if len(pool) <= max_rows:
        return np.sort(pool)

    rng = np.random.default_rng(int(base_seed) + 97 * int(bag_idx))

    if balance_imbalanced and y_pool is not None:
        yv = np.asarray(y_pool, dtype=np.float64)
        if len(yv) == len(pool):
            pos_mask = yv > 0.5
            pos_rate = float(np.mean(pos_mask))
            min_rate = min(pos_rate, 1.0 - pos_rate)
            if 0.0 < min_rate < float(imbalance_threshold):
                min_pool = pool[pos_mask] if pos_rate <= 0.5 else pool[~pos_mask]
                maj_pool = pool[~pos_mask] if pos_rate <= 0.5 else pool[pos_mask]
                n_min_target = int(round(max_rows * float(target_minority_frac)))
                n_min = min(len(min_pool), max(1, n_min_target))
                n_maj = min(len(maj_pool), max_rows - n_min)
                take_min = (
                    min_pool
                    if n_min >= len(min_pool)
                    else min_pool[rng.permutation(len(min_pool))[:n_min]]
                )
                take_maj = (
                    maj_pool
                    if n_maj >= len(maj_pool)
                    else maj_pool[rng.permutation(len(maj_pool))[:n_maj]]
                )
                return np.sort(np.concatenate([take_min, take_maj]))

    if recency_bag and timestamps is not None and len(recency_schedule) > 0:
        frac = float(recency_schedule[int(bag_idx) % len(recency_schedule)])
        if frac > 0.0:
            # Shuffle before sorting so tied timestamps sample uniformly.
            perm_pool = pool[rng.permutation(len(pool))]
            ts = np.asarray(timestamps)[perm_pool]
            order = np.argsort(ts, kind="stable")
            n_recent = min(max_rows, max(1, int(round(max_rows * frac))))
            n_rest = max_rows - n_recent
            recent_take = perm_pool[order[-n_recent:]]
            if n_rest <= 0:
                return np.sort(recent_take)
            older_pool = perm_pool[order[:-n_recent]]
            if len(older_pool) > n_rest:
                older_take = older_pool[rng.permutation(len(older_pool))[:n_rest]]
            else:
                older_take = older_pool
            return np.sort(np.concatenate([recent_take, older_take]))

    return np.sort(pool[rng.permutation(len(pool))[:max_rows]])


def resolve_torch_device(device: str = "auto", kumo_model: Any | None = None) -> str:
    """Resolve execution device cleanly for both GPU and CPU-only environments."""
    import torch

    req = str(device or "auto").strip().lower()
    if req == "auto":
        if kumo_model is not None and hasattr(kumo_model, "parameters"):
            try:
                first_param = next(kumo_model.parameters())
                p_dev = str(first_param.device)
                if not p_dev.startswith("cuda") or torch.cuda.is_available():
                    return p_dev
            except StopIteration:
                pass
        return "cuda" if torch.cuda.is_available() else "cpu"
    if req.startswith("cuda") and not torch.cuda.is_available():
        return "cpu"
    return req


def load_kumo_model(
    task_name: str,
    *,
    device: str,
    amp_enabled: bool,
    amp_precision: str,
    size: str = "large",
) -> Any:
    """Load pretrained `KumoTabular` and cast weights to match CUDA AMP dtype."""
    import sdm
    import torch

    model = sdm.models.KumoTabular(
        task=task_name,
        size=size,
        pretrained=True,
        device=device,
    ).eval()
    if device.startswith("cuda") and amp_enabled:
        if amp_precision == "bf16":
            model = model.to(dtype=torch.bfloat16)
        elif amp_precision == "fp16":
            model = model.to(dtype=torch.float16)
    return model


def _fit_predict_single_kumo_bag(
    kumo_model: Any,
    x_ctx: pd.DataFrame,
    y_ctx: np.ndarray,
    x_qry: pd.DataFrame,
    *,
    kind: str,
    num_estimators: int,
    query_batch_rows: int,
    model_seed: int,
    amp_enabled: bool,
    amp_precision: str,
    return_quantiles: bool = False,
    device: str = "auto",
) -> np.ndarray:
    """Fit one in-context `KumoTabular` bag and score `x_qry` in batches."""
    import sdm
    import torch

    dev = resolve_torch_device(device, kumo_model=kumo_model)
    is_cuda = dev.startswith("cuda")
    dev_type = "cuda" if is_cuda else "cpu"
    use_amp = bool(amp_enabled and is_cuda)

    stypes = {col: "numerical" for col in x_ctx.columns}
    x_ctx_t = sdm.TableTensor.from_pandas(df=x_ctx, stypes=stypes, device=dev)
    if kind == "binary":
        y_ctx_t = sdm.TableTensor.from_pandas(
            df=pd.DataFrame({"__target__": np.asarray(y_ctx, dtype=int)}),
            stypes={"__target__": "categorical"},
            device=dev,
        )
    else:
        y_ctx_t = sdm.TableTensor.from_pandas(
            df=pd.DataFrame({"__target__": np.asarray(y_ctx, dtype=float)}),
            stypes={"__target__": "numerical"},
            device=dev,
        )

    n_rows, n_cols = x_ctx.shape
    batch = 1 if (n_rows > 2_000 or n_rows * n_cols >= 50_000) else int(num_estimators)
    gen = torch.Generator(device=dev).manual_seed(int(model_seed))
    if not use_amp:
        dtype = torch.float32
    elif amp_precision == "bf16":
        dtype = torch.bfloat16
    elif amp_precision == "fp16":
        dtype = torch.float16
    else:
        dtype = torch.float32

    with (
        torch.inference_mode(),
        torch.amp.autocast(dev_type, dtype=dtype, enabled=use_amp),
    ):
        kumo_model.fit(
            x=x_ctx_t,
            y=y_ctx_t,
            num_estimators=int(num_estimators),
            estimator_batch_size=batch,
            generator=gen,
        )

    outputs: list[np.ndarray] = []
    for start in range(0, len(x_qry), int(query_batch_rows)):
        chunk = x_qry.iloc[start : start + int(query_batch_rows)].reset_index(drop=True)
        tbl = sdm.TableTensor.from_pandas(df=chunk, stypes=stypes, device=dev)
        with (
            torch.inference_mode(),
            torch.amp.autocast(dev_type, dtype=dtype, enabled=use_amp),
        ):
            out = kumo_model.predict(tbl)
        if kind == "binary":
            pred_df = out.to_pandas()
            if 1 in pred_df.columns:
                col = pred_df[1]
            elif "1" in pred_df.columns:
                col = pred_df["1"]
            else:
                col = pred_df.iloc[:, -1]
            outputs.append(col.to_numpy(np.float64))
        elif return_quantiles:
            arr_q = out.numerical.detach().to(dtype=torch.float32).cpu().numpy()
            if arr_q.ndim == 3:
                arr_q = arr_q.mean(axis=0)
            outputs.append(arr_q)
        else:
            arr_q = out.numerical.detach().to(dtype=torch.float32).cpu().numpy()
            if arr_q.ndim == 3:
                arr_q = arr_q.mean(axis=0)
            outputs.append(arr_q[:, arr_q.shape[1] // 2].astype(np.float64))

    try:
        kumo_model.clear()
    except Exception:
        pass
    if is_cuda:
        torch.cuda.empty_cache()

    if not outputs:
        return np.zeros((0, 999) if return_quantiles else 0, dtype=np.float64)
    return np.concatenate(outputs, axis=0)


def fit_predict_kumo_ensemble(
    x: pd.DataFrame,
    y: np.ndarray,
    pool_mask: np.ndarray,
    query_mask: np.ndarray,
    *,
    kind: str,
    kumo_model: Any,
    config: KumoEnsembleConfig = KumoEnsembleConfig(),
    timestamps: np.ndarray | None = None,
    return_quantiles: bool = False,
    preprocessor: Any | None = None,
) -> np.ndarray:
    """Run multi-bag / multi-seed `Kumo-Tabular-L` ensemble and average outputs.

    When `preprocessor` is supplied, only the sampled context rows and query
    rows are transformed on the fly, keeping host RAM bounded on large tables.
    """
    pool_idx = np.flatnonzero(pool_mask)
    qry_idx = np.flatnonzero(query_mask)
    if len(pool_idx) == 0 or len(qry_idx) == 0:
        if return_quantiles:
            return np.zeros((len(qry_idx), 999), dtype=np.float32)
        return np.zeros(len(qry_idx), dtype=np.float64)

    x_qry_raw = x.iloc[qry_idx].reset_index(drop=True)
    x_qry = preprocessor.transform(x_qry_raw) if preprocessor is not None else x_qry_raw

    y_pool = np.asarray(y, dtype=np.float64)[pool_idx]
    nat_pos_rate = float(np.mean(y_pool > 0.5)) if kind == "binary" else 0.0
    amp_enabled, amp_prec = resolve_amp_precision(config, kind)

    n_bags = max(1, int(config.n_context_bags))
    bag_preds: list[np.ndarray] = []

    for bag_idx in range(n_bags):
        ctx_idx = sample_context_indices(
            pool_idx,
            max_rows=int(config.context_rows),
            bag_idx=bag_idx,
            base_seed=int(config.context_seed),
            timestamps=timestamps,
            recency_bag=bool(config.recency_bag),
            recency_schedule=tuple(config.recency_schedule),
            y_pool=y_pool if kind == "binary" else None,
            balance_imbalanced=bool(config.balance_imbalanced) and kind == "binary",
            imbalance_threshold=float(config.imbalance_threshold),
            target_minority_frac=float(config.target_minority_frac),
        )
        x_ctx_raw = x.iloc[ctx_idx].reset_index(drop=True)
        x_ctx = (
            preprocessor.transform(x_ctx_raw) if preprocessor is not None else x_ctx_raw
        )
        y_ctx = y[ctx_idx]

        preds_b = _fit_predict_single_kumo_bag(
            kumo_model,
            x_ctx,
            y_ctx,
            x_qry,
            kind=kind,
            num_estimators=int(config.num_estimators),
            query_batch_rows=int(config.query_batch_rows),
            model_seed=int(config.model_seed) + 1009 * bag_idx,
            amp_enabled=amp_enabled,
            amp_precision=amp_prec,
            return_quantiles=return_quantiles,
            device=str(config.device),
        )
        if kind == "binary" and bool(config.balance_imbalanced):
            ctx_pos_rate = float(np.mean(np.asarray(y_ctx, dtype=np.float64) > 0.5))
            if abs(ctx_pos_rate - nat_pos_rate) > 1e-3:
                preds_b = apply_bayes_prior_shift(
                    preds_b,
                    natural_pos_rate=nat_pos_rate,
                    context_pos_rate=ctx_pos_rate,
                )
        bag_preds.append(preds_b)

    return np.mean(np.stack(bag_preds, axis=0), axis=0)
