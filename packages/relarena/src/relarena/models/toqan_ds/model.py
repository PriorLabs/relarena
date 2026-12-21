"""Relational feature synthesis via ``toqan-ds`` paired with LightGBM or Kumo.

Flattens a censored relational database strictly inductively with ``toqan-ds``:
DuckDB DFS v3+ (`build_dfs_features`), stationary matured outcome history
(`build_outcome_history_features`), optional point-in-time text embeddings
(`build_text_features`), and label-free cleaning (`filter_label_free_features`
and `RobustFMPreprocessor`).

Two models share this package:

- ``toqan-ds-lightgbm``: CPU-only LightGBM over ``toqan-ds`` features with a
  train-only 15% temporal early-stopping split and full-train refit via
  RelArena's shared `relarena.models._shared.gbdt.lgb` helper.
- ``toqan-ds-kumo``: multi-bag / multi-seed NVIDIA `Kumo-Tabular-L`
  (`structured-data-models`) over ``toqan-ds`` features with train-fit
  `RobustFMPreprocessor` and deterministic single-head hurdle / log1p / raw
  quantile scoring (no internal holdout, no blending).

All optional dependencies (`toqan_ds`, `lightgbm`, `sdm`, `torch`,
`sentence_transformers`) are imported lazily inside `fit` and `predict` so
baseline discovery works without optional extras installed.
"""

from __future__ import annotations

import gc
from typing import Any

import numpy as np
import pandas as pd
from pandas.api.types import is_bool_dtype, is_numeric_dtype
from relbench.base import Database, EntityTask, Table, TaskType

from relarena.models._shared.gbdt.lgb import fit_lgb, predict_lgb
from relarena.models.toqan_ds.hurdle import (
    hurdle_mae_from_quantiles,
    invert_log1p_quantiles,
    select_deterministic_regression_head,
)
from relarena.models.toqan_ds.kumo import (
    KumoEnsembleConfig,
    fit_predict_kumo_ensemble,
    load_kumo_model,
    resolve_amp_precision,
)
from relarena_core.model import RelArenaModel
from relarena_core.registry import register_model
from relarena_core.search_space import SearchSpace

_LGBM_PARAMS: dict[str, Any] = {
    "learning_rate": 0.03,
    "num_leaves": 63,
    "min_data_in_leaf": 50,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "feature_fraction": 0.7,
    "force_col_wise": True,
}

_LGBM_DEFAULTS: dict[str, Any] = {
    "n_estimators": 2000,
    "early_stopping_rounds": 100,
    "val_frac": 0.15,
    "fallback_n_estimators": 500,
    "min_text_coverage": 0.20,
    "preprocess_fm": False,
    "threads": 8,
    "memory_limit": "32GiB",
    "device": "auto",
    "text_backend": "auto",
}

#: Fixed LightGBM configuration (DFS v3+ + stationary outcome history).
TOQAN_DS_DEFAULTS: dict[str, Any] = {
    "use_outcome_history": True,
    "use_text": False,
}

#: Single-configuration untunable search space for `toqan-ds-lightgbm`.
#: Boosting rounds are selected via a train-only 15% temporal early-stopping
#: split inside `fit`.
TOQAN_DS_SPACE = SearchSpace(
    default_overrides=dict(TOQAN_DS_DEFAULTS),
)

#: Fixed Kumo-Tabular-L configuration (DFS v3+ + dense text + stationary outcome
#: history).
TOQAN_DS_KUMO_DEFAULTS: dict[str, Any] = {
    "use_outcome_history": True,
    "use_text": True,
}

#: Single-configuration untunable search space for `toqan-ds-kumo`.
TOQAN_DS_KUMO_SPACE = SearchSpace(
    default_overrides=dict(TOQAN_DS_KUMO_DEFAULTS),
)

_KUMO_DEFAULTS: dict[str, Any] = {
    "num_estimators": 16,
    "n_bags": 4,
    "context_rows": 100_000,
    "query_batch_rows": 8192,
    "recency_bag": True,
    "balance_imbalanced": True,
    "precision": "auto",
    "size": "large",
    "min_text_coverage": 0.20,
    "corr_threshold": None,
    "enable_hurdle": True,
    "enable_log1p": True,
    "threads": 8,
    "memory_limit": "32GiB",
    "device": "auto",
    "text_backend": "auto",
    "text_batch_size": 2048,
}


def _extract_db(
    db: Database,
) -> tuple[
    dict[str, pd.DataFrame],
    dict[str, str],
    dict[str, str | None],
    dict[str, dict[str, str]],
]:
    """Convert a censored RelBench `Database` into plain schema dictionaries."""
    tables, time_cols, pkeys, fkeys = {}, {}, {}, {}
    for name, tbl in db.table_dict.items():
        df = tbl.df.copy()
        if tbl.time_col:
            df[tbl.time_col] = pd.to_datetime(df[tbl.time_col])
            time_cols[name] = str(tbl.time_col)
        tables[name] = df
        pkeys[name] = str(tbl.pkey_col) if tbl.pkey_col is not None else None
        fkeys[name] = {
            str(k): str(v) for k, v in (tbl.fkey_col_to_pkey_table or {}).items()
        }
    return tables, time_cols, pkeys, fkeys


def _examples(table: Table, task: EntityTask) -> pd.DataFrame:
    """Build the row-aligned anchor frame expected by `toqan_ds`."""
    data: dict[str, Any] = {
        "row_id": np.arange(len(table.df), dtype=np.int64),
        str(task.entity_col): table.df[task.entity_col].to_numpy(),
    }
    if task.time_col is not None:
        data["seed_time"] = pd.to_datetime(table.df[task.time_col]).to_numpy()
    return pd.DataFrame(data)


def _normalize_timestamps_ns(series: pd.Series) -> np.ndarray:
    """Convert a datetime-like series to UTC-naive `datetime64[ns]` int64."""
    ts = pd.to_datetime(series)
    if isinstance(ts.dtype, pd.DatetimeTZDtype):
        ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
    return ts.astype("datetime64[ns]").astype("int64").to_numpy(copy=False)


def _visible_cutoff(
    task: EntityTask, train_table: Table, phase: str | None
) -> pd.Timestamp | None:
    """Infer the phase visibility cutoff without assuming `task.dataset` exists."""
    ds = getattr(task, "dataset", None)
    val_raw = getattr(ds, "val_timestamp", None) if ds is not None else None
    test_raw = getattr(ds, "test_timestamp", None) if ds is not None else None
    if phase == "inner":
        return pd.Timestamp(val_raw) if val_raw is not None else None
    if phase == "outer":
        return pd.Timestamp(test_raw) if test_raw is not None else None
    if val_raw is not None and test_raw is not None and task.time_col is not None:
        ts = pd.to_datetime(train_table.df[task.time_col])
        if isinstance(ts.dtype, pd.DatetimeTZDtype):
            ts = ts.dt.tz_convert("UTC").dt.tz_localize(None)
        if not ts.empty and pd.Timestamp(ts.max()) >= pd.Timestamp(val_raw):
            return pd.Timestamp(test_raw)
        return pd.Timestamp(val_raw)
    raw = val_raw if val_raw is not None else test_raw
    return pd.Timestamp(raw) if raw is not None else None


def _append_block(base: pd.DataFrame, block: pd.DataFrame) -> pd.DataFrame:
    """Concatenate non-`row_id` feature columns from `block` onto `base`."""
    cols = [c for c in block.columns if c != "row_id"]
    if not cols:
        return base
    return pd.concat([base, block[cols].reset_index(drop=True)], axis=1)


def _fit_toqan_plans(
    task: EntityTask,
    db: Database,
    train_table: Table,
    *,
    use_outcome_history: bool,
    use_text: bool,
    phase: str | None,
    seed: int,
    threads: int,
    memory_limit: str,
    device: str,
    text_backend: str,
    text_batch_size: int | None = None,
) -> tuple[
    pd.DataFrame,
    dict[str, Any],
    dict[str, Any] | None,
    dict[str, Any] | None,
    pd.DataFrame | None,
]:
    """Fit strictly inductive `toqan_ds` DFS, text, and outcome-history plans."""
    from toqan_ds import (
        build_dfs_features,
        build_outcome_history_features,
        build_text_features,
        resolve_device_safe,
    )

    cutoff_col = "seed_time" if task.time_col is not None else None
    ent_col, ent_tbl = str(task.entity_col), str(task.entity_table)
    tables, time_cols, pkeys, fkeys = _extract_db(db)
    ex_fit = _examples(train_table, task)
    schema_kw: dict[str, Any] = {
        "cutoff_column": cutoff_col,
        "time_columns": time_cols,
        "entity_table": ent_tbl,
        "primary_keys": pkeys,
        "foreign_keys": fkeys,
        "threads": threads,
        "memory_limit": memory_limit,
    }

    dfs_res = build_dfs_features(
        ex_fit,
        tables,
        key_columns=[ent_col],
        train_count=len(ex_fit),
        max_features=None,
        preset="v3",
        filter_target_names=False,  # Task labels are separate from feature tables.
        **schema_kw,
    )
    df_fit = dfs_res.features.reset_index(drop=True)

    txt_plan: dict[str, Any] | None = None
    if use_text:
        text_kw: dict[str, Any] = {
            "key_columns": [ent_col],
            "train_count": len(ex_fit),
            "backend": text_backend,
            "filter_target_names": False,
            "device": resolve_device_safe(device),
            "seed": seed,
            **schema_kw,
        }
        if text_batch_size is not None:
            text_kw["batch_size"] = int(text_batch_size)
        txt_res = build_text_features(ex_fit, tables, **text_kw)
        txt_plan = txt_res.plan
        df_fit = _append_block(df_fit, txt_res.features)

    oh_plan: dict[str, Any] | None = None
    oh_labels: pd.DataFrame | None = None
    if (
        use_outcome_history
        and task.time_col is not None
        and getattr(task, "timedelta", None) is not None
    ):
        lbl_df = pd.DataFrame(
            {
                ent_col: train_table.df[ent_col].to_numpy(),
                "seed_time": pd.to_datetime(train_table.df[task.time_col]).to_numpy(),
                str(task.target_col): train_table.df[task.target_col].to_numpy(),
            }
        )
        oh_res = build_outcome_history_features(
            ex_fit,
            tables,
            lbl_df,
            horizon_timedelta=task.timedelta,
            entity_col=ent_col,
            target_col=str(task.target_col),
            visible_cutoff=_visible_cutoff(task, train_table, phase),
            stationary_only=True,
            **schema_kw,
        )
        oh_plan, oh_labels = oh_res.plan, lbl_df
        df_fit = _append_block(df_fit, oh_res.features)

    return df_fit, dfs_res.plan, txt_plan, oh_plan, oh_labels


def _apply_toqan_plans(
    task: EntityTask,
    db: Database,
    table: Table,
    *,
    dfs_plan: dict[str, Any],
    txt_plan: dict[str, Any] | None,
    oh_plan: dict[str, Any] | None,
    oh_labels: pd.DataFrame | None,
    threads: int,
    memory_limit: str,
) -> pd.DataFrame:
    """Replay fitted `toqan_ds` plans point-in-time on `table`."""
    from toqan_ds import apply_dfs_plan, apply_outcome_history_plan, apply_text_plan

    tables, _, _, _ = _extract_db(db)
    ex_eval = _examples(table, task)
    exec_kw = {"threads": threads, "memory_limit": memory_limit}

    df_eval = apply_dfs_plan(dfs_plan, ex_eval, tables, **exec_kw).reset_index(
        drop=True
    )
    if txt_plan is not None:
        df_eval = _append_block(
            df_eval, apply_text_plan(txt_plan, ex_eval, tables, **exec_kw)
        )
    if oh_plan is not None and oh_labels is not None:
        df_eval = _append_block(
            df_eval,
            apply_outcome_history_plan(oh_plan, ex_eval, tables, oh_labels, **exec_kw),
        )
    return df_eval


def _prepare_lgbm_frame(
    df: pd.DataFrame, cols: list[str], cat_cols: list[str] | None = None
) -> tuple[pd.DataFrame, list[str]]:
    """Coerce numeric columns to finite float32 and categoricals to object."""
    fit_mode = cat_cols is None
    known_cats = set(cat_cols or ())
    out_cats: list[str] = [] if fit_mode else list(cat_cols or ())
    out: dict[str, Any] = {}
    for col in cols:
        if col not in df.columns:
            out[col] = (
                pd.Series([None] * len(df), dtype="object")
                if col in known_cats
                else np.full(len(df), np.nan, dtype=np.float32)
            )
            continue
        series = df[col]
        is_cat = (
            (not is_numeric_dtype(series) and not is_bool_dtype(series))
            if fit_mode
            else (col in known_cats)
        )
        if is_cat:
            if fit_mode:
                out_cats.append(col)
            out[col] = (
                series.astype("string").where(series.notna(), None).astype("object")
            )
        else:
            arr = (
                series.to_numpy(dtype=np.float32, na_value=np.nan, copy=True)
                if (is_numeric_dtype(series) or is_bool_dtype(series))
                else pd.to_numeric(series, errors="coerce").to_numpy(
                    dtype=np.float32, na_value=np.nan, copy=True
                )
            )
            arr[~np.isfinite(arr)] = np.nan
            out[col] = arr
    return pd.DataFrame(out), out_cats


def _align_selected(df: pd.DataFrame, selected_cols: list[str]) -> pd.DataFrame:
    """Select `row_id` plus exact `selected_cols`, padding absent columns with NaN."""
    missing = [c for c in selected_cols if c not in df.columns]
    if missing:
        pad = pd.DataFrame(np.nan, index=df.index, columns=missing)
        df = pd.concat([df, pad], axis=1)
    return df[["row_id", *selected_cols]].reset_index(drop=True)


def _clip_regression(pred: np.ndarray, clip_min: float | None) -> np.ndarray:
    """Apply universal lower bound clipping for non-negative targets."""
    arr = np.asarray(pred, dtype=np.float64).reshape(-1)
    if clip_min is not None:
        arr = np.maximum(arr, float(clip_min))
    return arr


def _make_temporal_es_split(
    ts_ns: np.ndarray | None,
    y: np.ndarray,
    *,
    is_binary: bool,
    val_frac: float,
    seed: int,
) -> tuple[np.ndarray, np.ndarray] | None:
    """Build a train-only temporal (or row-order) early-stopping split."""
    n = len(y)
    if not (0.0 < float(val_frac) < 1.0):
        return None
    n_val = int(round(n * float(val_frac)))
    if n < 100 or n_val < 20 or (n - n_val) < 50:
        return None

    order = (
        np.argsort(ts_ns, kind="stable")
        if ts_ns is not None
        else np.arange(n, dtype=np.int64)
    )
    tr_idx = order[:-n_val]
    va_idx = order[-n_val:]

    if is_binary:
        tr_classes = np.unique(y[tr_idx] > 0.5)
        va_classes = np.unique(y[va_idx] > 0.5)
        if len(tr_classes) < 2 or len(va_classes) < 2:
            rng = np.random.default_rng(int(seed))
            pos = np.flatnonzero(y > 0.5)
            neg = np.flatnonzero(y <= 0.5)
            if len(pos) < 5 or len(neg) < 5:
                return None
            rng.shuffle(pos)
            rng.shuffle(neg)
            n_vp = max(1, int(round(len(pos) * float(val_frac))))
            n_vn = max(1, int(round(len(neg) * float(val_frac))))
            va_idx = np.sort(np.concatenate([pos[:n_vp], neg[:n_vn]]))
            tr_idx = np.sort(np.concatenate([pos[n_vp:], neg[n_vn:]]))
            return tr_idx, va_idx

    return np.sort(tr_idx), np.sort(va_idx)


def _select_lgbm_boost_rounds(
    x_fit: pd.DataFrame,
    cat_cols: list[str],
    y_fit: pd.Series,
    ts_fit: np.ndarray | None,
    task_type: TaskType,
    *,
    params: dict[str, Any],
    max_boost_round: int,
    fallback_boost_round: int,
    early_stopping_rounds: int,
    val_frac: float,
    seed: int,
) -> int:
    """Select LightGBM boosting rounds via a train-only 15% temporal split."""
    import lightgbm as lgb

    fallback = max(1, min(int(max_boost_round), int(fallback_boost_round)))
    if int(early_stopping_rounds) <= 0:
        return fallback

    is_binary = task_type == TaskType.BINARY_CLASSIFICATION
    es_split = _make_temporal_es_split(
        ts_fit,
        y_fit.to_numpy(dtype=np.float64),
        is_binary=is_binary,
        val_frac=float(val_frac),
        seed=int(seed),
    )
    if es_split is None:
        return fallback

    tr_idx, va_idx = es_split
    feature_cols = list(x_fit.columns)
    lgb_cols = [f"f{i}" for i in range(len(feature_cols))]
    lgb_cat_cols = [lgb_cols[feature_cols.index(c)] for c in cat_cols]

    x_tr = x_fit.iloc[tr_idx].copy()
    x_va = x_fit.iloc[va_idx].copy()
    for c in cat_cols:
        dtype = pd.CategoricalDtype(
            categories=x_tr[c].astype("category").cat.categories
        )
        x_tr[c] = x_tr[c].astype(dtype)
        x_va[c] = x_va[c].astype(dtype)
    x_tr.columns = lgb_cols
    x_va.columns = lgb_cols

    y_tr = y_fit.iloc[tr_idx].to_numpy(dtype=np.int64 if is_binary else np.float64)
    y_va = y_fit.iloc[va_idx].to_numpy(dtype=np.int64 if is_binary else np.float64)

    es_params = dict(params)
    es_params.update(
        objective="binary" if is_binary else "regression_l1",
        metric="auc" if is_binary else "l1",
        verbosity=-1,
        seed=int(seed),
    )
    dtrain = lgb.Dataset(x_tr, label=y_tr, categorical_feature=lgb_cat_cols or "auto")
    dval = lgb.Dataset(
        x_va,
        label=y_va,
        reference=dtrain,
        categorical_feature=lgb_cat_cols or "auto",
    )
    booster = lgb.train(
        es_params,
        dtrain,
        num_boost_round=int(max_boost_round),
        valid_sets=[dval],
        callbacks=[lgb.early_stopping(int(early_stopping_rounds), verbose=False)],
    )
    best_iter = int(getattr(booster, "best_iteration", 0) or 0)
    return max(1, best_iter) if best_iter > 0 else int(max_boost_round)


@register_model(search_space=TOQAN_DS_SPACE)
class ToqanDSLightGBMModel(RelArenaModel):
    """DuckDB DFS v3+ and stationary outcome history via ``toqan-ds`` + LightGBM."""

    name = "toqan-ds-lightgbm"
    refit_on_full_data = True
    supported_task_types = frozenset(
        {TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION}
    )

    def fit(
        self,
        task: EntityTask,
        db: Database,
        train_table: Table,
        val_table: Table | None,
        *,
        seed: int,
        time_limit: float | None = None,
    ) -> None:
        """Fit strictly inductive ``toqan-ds`` plans and LightGBM on `train_table`."""
        del val_table, time_limit
        from toqan_ds import RobustFMPreprocessor, filter_label_free_features

        cfg = {**_LGBM_DEFAULTS, **TOQAN_DS_DEFAULTS, **self.config}
        threads = int(cfg["threads"])
        memory_limit = str(cfg["memory_limit"])
        phase = self.run_identity.phase if self.run_identity is not None else None

        df_fit, self._dfs_plan, self._txt_plan, self._oh_plan, self._oh_labels = (
            _fit_toqan_plans(
                task,
                db,
                train_table,
                use_outcome_history=bool(cfg["use_outcome_history"]),
                use_text=bool(cfg["use_text"]),
                phase=phase,
                seed=seed,
                threads=threads,
                memory_limit=memory_limit,
                device=str(cfg["device"]),
                text_backend=str(cfg["text_backend"]),
            )
        )

        y_num = pd.to_numeric(train_table.df[task.target_col], errors="coerce")
        valid = np.isfinite(y_num.to_numpy(dtype=np.float64))
        df_fit = df_fit.loc[valid].reset_index(drop=True)
        y_fit = y_num.loc[valid].reset_index(drop=True)
        if task.task_type == TaskType.BINARY_CLASSIFICATION:
            y_fit = (y_fit > 0.5).astype(np.int64)

        ts_fit: np.ndarray | None = (
            _normalize_timestamps_ns(train_table.df[task.time_col])[valid]
            if task.time_col is not None
            else None
        )

        selected, _ = filter_label_free_features(
            df_fit,
            min_text_coverage=float(cfg["min_text_coverage"]),
            drop_exact_duplicates=True,
            seed=seed,
        )
        if not selected:
            raise ValueError("toqan-ds produced no non-constant features.")
        self._selected_cols = list(selected)
        self._threads, self._memory_limit = threads, memory_limit

        self._fm_prep: Any = None
        if bool(cfg["preprocess_fm"]):
            self._fm_prep = RobustFMPreprocessor(seed=seed).fit(
                df_fit[self._selected_cols]
            )
            x_fit = self._fm_prep.transform(df_fit[self._selected_cols])
            self._cat_cols: list[str] = []
        else:
            x_fit, self._cat_cols = _prepare_lgbm_frame(df_fit, self._selected_cols)

        lgbm_params = {**_LGBM_PARAMS, "n_jobs": threads}
        best_iter = _select_lgbm_boost_rounds(
            x_fit,
            self._cat_cols,
            y_fit,
            ts_fit,
            task.task_type,
            params=lgbm_params,
            max_boost_round=int(cfg["n_estimators"]),
            fallback_boost_round=int(cfg["fallback_n_estimators"]),
            early_stopping_rounds=int(cfg["early_stopping_rounds"]),
            val_frac=float(cfg["val_frac"]),
            seed=seed,
        )
        self._best_iteration = best_iter
        self._fitted = fit_lgb(
            x_fit,
            self._cat_cols,
            y_fit,
            task.task_type,
            seed=seed,
            params=lgbm_params,
            num_boost_round=best_iter,
        )

    def predict(self, task: EntityTask, db: Database, table: Table) -> np.ndarray:
        """Replay fitted ``toqan-ds`` feature plans and predict with LightGBM."""
        if len(table.df) == 0:
            return np.zeros(0, dtype=np.float64)

        df_eval = _apply_toqan_plans(
            task,
            db,
            table,
            dfs_plan=self._dfs_plan,
            txt_plan=self._txt_plan,
            oh_plan=self._oh_plan,
            oh_labels=self._oh_labels,
            threads=self._threads,
            memory_limit=self._memory_limit,
        )
        if self._fm_prep is not None:
            x_eval = self._fm_prep.transform(df_eval)
        else:
            x_eval, _ = _prepare_lgbm_frame(
                df_eval, self._selected_cols, self._cat_cols
            )
        return np.asarray(predict_lgb(self._fitted, x_eval), dtype=np.float64).reshape(
            -1
        )


@register_model(search_space=TOQAN_DS_KUMO_SPACE)
class ToqanDSKumoModel(RelArenaModel):
    """``toqan-ds`` relational features paired with ``Kumo-Tabular-L``."""

    name = "toqan-ds-kumo"
    refit_on_full_data = True
    supported_task_types = frozenset(
        {TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION}
    )

    def fit(
        self,
        task: EntityTask,
        db: Database,
        train_table: Table,
        val_table: Table | None,
        *,
        seed: int,
        time_limit: float | None = None,
    ) -> None:
        """Fit ``toqan-ds`` plans, FM preprocessor, and deterministic regression head.

        `Kumo-Tabular-L` performs in-context inference at `predict` time, so
        `fit` builds strictly inductive feature plans, applies label-free
        feature filtering, fits `RobustFMPreprocessor` on `train_table`, and
        selects the deterministic regression head from `y_fit` alone.
        """
        del val_table, time_limit
        from toqan_ds import RobustFMPreprocessor, filter_label_free_features

        cfg = {**_KUMO_DEFAULTS, **TOQAN_DS_KUMO_DEFAULTS, **self.config}
        threads = int(cfg["threads"])
        memory_limit = str(cfg["memory_limit"])
        phase = self.run_identity.phase if self.run_identity is not None else None

        self._cfg = cfg
        self._seed = int(seed)
        self._kind = (
            "binary"
            if task.task_type == TaskType.BINARY_CLASSIFICATION
            else "regression"
        )
        self._threads = threads
        self._memory_limit = memory_limit

        df_fit, self._dfs_plan, self._txt_plan, self._oh_plan, self._oh_labels = (
            _fit_toqan_plans(
                task,
                db,
                train_table,
                use_outcome_history=bool(cfg["use_outcome_history"]),
                use_text=bool(cfg["use_text"]),
                phase=phase,
                seed=self._seed,
                threads=threads,
                memory_limit=memory_limit,
                device=str(cfg["device"]),
                text_backend=str(cfg["text_backend"]),
                text_batch_size=int(cfg["text_batch_size"]),
            )
        )

        y_raw = pd.to_numeric(
            train_table.df[task.target_col], errors="coerce"
        ).to_numpy(dtype=np.float64)
        valid = np.isfinite(y_raw)
        df_fit = df_fit.loc[valid].reset_index(drop=True)
        y_fit = y_raw[valid]
        if self._kind == "binary":
            y_fit = (y_fit > 0.5).astype(np.float64)

        self._ts_fit: np.ndarray | None = (
            _normalize_timestamps_ns(train_table.df[task.time_col])[valid]
            if task.time_col is not None
            else None
        )

        selected, _ = filter_label_free_features(
            df_fit,
            min_text_coverage=float(cfg["min_text_coverage"]),
            drop_exact_duplicates=True,
            corr_threshold=cfg["corr_threshold"],
            seed=self._seed,
        )
        if not selected:
            raise ValueError("toqan-ds produced no non-constant features.")
        self._selected_cols = list(selected)
        self._df_fit_raw = _align_selected(df_fit, self._selected_cols)
        self._prep = RobustFMPreprocessor(seed=self._seed).fit(self._df_fit_raw)
        self._y_fit = y_fit

        self._reg_head = "direct_raw"
        self._clip_min: float | None = None
        if self._kind != "binary":
            self._reg_head, self._clip_min = select_deterministic_regression_head(
                y_fit,
                enable_hurdle=bool(cfg["enable_hurdle"]),
                enable_log1p=bool(cfg["enable_log1p"]),
            )

    def predict(self, task: EntityTask, db: Database, table: Table) -> np.ndarray:
        """Replay fitted ``toqan-ds`` plans and run in-context ``Kumo-Tabular-L``."""
        if len(table.df) == 0:
            return np.zeros(0, dtype=np.float64)

        from toqan_ds import resolve_device_safe

        cfg = self._cfg
        dev = resolve_device_safe(str(cfg["device"]))
        is_cuda = dev.startswith("cuda")
        torch_mod: Any = None
        if is_cuda:
            import torch as _torch

            torch_mod = _torch

        df_eval = _apply_toqan_plans(
            task,
            db,
            table,
            dfs_plan=self._dfs_plan,
            txt_plan=self._txt_plan,
            oh_plan=self._oh_plan,
            oh_labels=self._oh_labels,
            threads=self._threads,
            memory_limit=self._memory_limit,
        )
        df_eval_sel = _align_selected(df_eval, self._selected_cols)

        n_fit = len(self._df_fit_raw)
        n_eval = len(df_eval_sel)
        df_all = pd.concat([self._df_fit_raw, df_eval_sel], ignore_index=True)
        y_all = np.concatenate([self._y_fit, np.zeros(n_eval, dtype=np.float64)])

        ts_all: np.ndarray | None = None
        if self._ts_fit is not None and task.time_col is not None:
            ts_eval = _normalize_timestamps_ns(table.df[task.time_col])
            ts_all = np.concatenate([self._ts_fit, ts_eval])

        fit_mask = np.zeros(n_fit + n_eval, dtype=bool)
        fit_mask[:n_fit] = True
        qry_mask = ~fit_mask

        ens_cfg = KumoEnsembleConfig(
            num_estimators=int(cfg["num_estimators"]),
            n_context_bags=int(cfg["n_bags"]),
            context_rows=int(cfg["context_rows"]),
            query_batch_rows=int(cfg["query_batch_rows"]),
            model_seed=self._seed,
            context_seed=self._seed + 1000,
            recency_bag=(
                bool(cfg["recency_bag"])
                and n_fit > int(cfg["context_rows"])
                and ts_all is not None
            ),
            balance_imbalanced=(
                bool(cfg["balance_imbalanced"]) and self._kind == "binary"
            ),
            precision=str(cfg["precision"]),
            size=str(cfg["size"]),
            device=dev,
        )

        if self._kind == "binary":
            amp_en, amp_prec = resolve_amp_precision(ens_cfg, "binary")
            kumo_clf = load_kumo_model(
                "classification",
                device=dev,
                amp_enabled=amp_en,
                amp_precision=amp_prec,
                size=ens_cfg.size,
            )
            preds = fit_predict_kumo_ensemble(
                df_all,
                y_all,
                fit_mask,
                qry_mask,
                kind="binary",
                kumo_model=kumo_clf,
                config=ens_cfg,
                timestamps=ts_all,
                preprocessor=self._prep,
            )
            del kumo_clf
            gc.collect()
            if torch_mod is not None:
                torch_mod.cuda.empty_cache()
            return np.clip(np.asarray(preds, dtype=np.float64).reshape(-1), 0.0, 1.0)

        reg_amp_en, reg_amp_prec = resolve_amp_precision(ens_cfg, "regression")
        head = self._reg_head

        if head == "direct_raw":
            kumo_reg = load_kumo_model(
                "regression",
                device=dev,
                amp_enabled=reg_amp_en,
                amp_precision=reg_amp_prec,
                size=ens_cfg.size,
            )
            pred = fit_predict_kumo_ensemble(
                df_all,
                y_all,
                fit_mask,
                qry_mask,
                kind="regression",
                kumo_model=kumo_reg,
                config=ens_cfg,
                timestamps=ts_all,
                preprocessor=self._prep,
            )
            del kumo_reg
        elif head == "direct_log1p":
            kumo_reg = load_kumo_model(
                "regression",
                device=dev,
                amp_enabled=reg_amp_en,
                amp_precision=reg_amp_prec,
                size=ens_cfg.size,
            )
            y_log = np.log1p(np.maximum(y_all, 0.0))
            p_log = fit_predict_kumo_ensemble(
                df_all,
                y_log,
                fit_mask,
                qry_mask,
                kind="regression",
                kumo_model=kumo_reg,
                config=ens_cfg,
                timestamps=ts_all,
                preprocessor=self._prep,
            )
            pred = np.maximum(np.expm1(np.clip(p_log, -20.0, 40.0)), 0.0)
            del kumo_reg
        else:
            # Load P(Y > 0) classifier and conditional quantile regressor
            # sequentially so peak GPU memory stays bounded.
            clf_cfg = KumoEnsembleConfig(
                num_estimators=ens_cfg.num_estimators,
                n_context_bags=ens_cfg.n_context_bags,
                context_rows=ens_cfg.context_rows,
                query_batch_rows=ens_cfg.query_batch_rows,
                model_seed=ens_cfg.model_seed,
                context_seed=ens_cfg.context_seed,
                recency_bag=ens_cfg.recency_bag,
                recency_schedule=ens_cfg.recency_schedule,
                balance_imbalanced=False,
                precision=ens_cfg.precision,
                use_fp16=ens_cfg.use_fp16,
                size=ens_cfg.size,
                device=dev,
            )
            clf_amp_en, clf_amp_prec = resolve_amp_precision(clf_cfg, "binary")
            kumo_clf = load_kumo_model(
                "classification",
                device=dev,
                amp_enabled=clf_amp_en,
                amp_precision=clf_amp_prec,
                size=clf_cfg.size,
            )
            y_bin = (y_all > 0.0).astype(np.float64)
            p_pos = fit_predict_kumo_ensemble(
                df_all,
                y_bin,
                fit_mask,
                qry_mask,
                kind="binary",
                kumo_model=kumo_clf,
                config=clf_cfg,
                timestamps=ts_all,
                preprocessor=self._prep,
            )
            del kumo_clf
            gc.collect()
            if torch_mod is not None:
                torch_mod.cuda.empty_cache()

            fit_pos = fit_mask & (y_all > 0.0)
            kumo_reg = load_kumo_model(
                "regression",
                device=dev,
                amp_enabled=reg_amp_en,
                amp_precision=reg_amp_prec,
                size=ens_cfg.size,
            )
            if head == "hurdle_log1p":
                y_log = np.log1p(np.maximum(y_all, 0.0))
                q_log = fit_predict_kumo_ensemble(
                    df_all,
                    y_log,
                    fit_pos,
                    qry_mask,
                    kind="regression",
                    kumo_model=kumo_reg,
                    config=ens_cfg,
                    timestamps=ts_all,
                    return_quantiles=True,
                    preprocessor=self._prep,
                )
                pred = hurdle_mae_from_quantiles(
                    p_pos,
                    invert_log1p_quantiles(q_log),
                    clip_min=self._clip_min,
                    clip_max=None,
                )
            else:
                q_raw = fit_predict_kumo_ensemble(
                    df_all,
                    y_all,
                    fit_pos,
                    qry_mask,
                    kind="regression",
                    kumo_model=kumo_reg,
                    config=ens_cfg,
                    timestamps=ts_all,
                    return_quantiles=True,
                    preprocessor=self._prep,
                )
                pred = hurdle_mae_from_quantiles(
                    p_pos,
                    q_raw,
                    clip_min=self._clip_min,
                    clip_max=None,
                )
            del kumo_reg

        gc.collect()
        if torch_mod is not None:
            torch_mod.cuda.empty_cache()

        return _clip_regression(pred, self._clip_min)
