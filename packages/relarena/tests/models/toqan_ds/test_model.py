"""Tests for the ``toqan-ds-lightgbm`` and ``toqan-ds-kumo`` RelArena models."""

from __future__ import annotations

import subprocess
import sys
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from relbench.base import Database, Table, TaskType

from relarena.models.toqan_ds import (
    TOQAN_DS_DEFAULTS,
    TOQAN_DS_KUMO_DEFAULTS,
    TOQAN_DS_KUMO_SPACE,
    TOQAN_DS_SPACE,
    ToqanDSKumoModel,
    ToqanDSLightGBMModel,
)
from relarena.models.toqan_ds import model as model_module
from relarena.models.toqan_ds.hurdle import (
    hurdle_mae_from_quantiles,
    invert_log1p_quantiles,
    select_deterministic_regression_head,
)
from relarena.models.toqan_ds.kumo import (
    apply_bayes_prior_shift,
    sample_context_indices,
)
from relarena_core.registry import registry
from relarena_core.search_space import TaskStats, resolve_search_space
from relarena_core.tuner import plan_configs


def _synthetic_task(
    task_type: TaskType = TaskType.BINARY_CLASSIFICATION,
    *,
    with_dataset: bool = True,
    with_text: bool = False,
    n_entities: int = 40,
    zero_inflated: bool = False,
    heavy_tailed: bool = False,
    seed: int = 0,
) -> tuple[Any, Database, Table, Table]:
    rng = np.random.default_rng(seed)
    uids = np.arange(n_entities, dtype=np.int64)
    countries = rng.choice(["US", "DE", "FR"], size=n_entities)
    ages = rng.integers(20, 65, size=n_entities).astype(float)
    users_data: dict[str, Any] = {"uid": uids, "country": countries, "age": ages}
    if with_text:
        users_data["bio"] = [
            f"customer profile segment {i % 25} preferring electronics and books {i}"
            for i in range(n_entities)
        ]
    users = Table(
        df=pd.DataFrame(users_data),
        fkey_col_to_pkey_table={},
        pkey_col="uid",
        time_col=None,
    )

    event_rows = []
    base = pd.Timestamp("2023-01-01")
    for uid in uids:
        for k in range(5):
            event_rows.append(
                {
                    "eid": int(uid * 5 + k),
                    "uid": int(uid),
                    "ev_time": base + pd.Timedelta(days=int(k * 10 + (uid % 5))),
                    "amount": float((uid + 1) * (k + 1)),
                }
            )
    events = Table(
        df=pd.DataFrame(event_rows),
        fkey_col_to_pkey_table={"uid": "users"},
        pkey_col="eid",
        time_col="ev_time",
    )
    db = Database({"users": users, "events": events})

    tr_uids = np.tile(uids, 2)
    tr_times = pd.to_datetime(["2023-02-15"] * n_entities + ["2023-03-15"] * n_entities)
    if task_type == TaskType.BINARY_CLASSIFICATION:
        y: np.ndarray = ((tr_uids % 2) == 0).astype(np.int64)
    else:
        y = (
            (tr_uids.astype(np.float64) * 0.5)
            + 1.0
            + rng.normal(0.0, 0.1, len(tr_uids))
        )
        y = np.maximum(y, 0.1)
        if heavy_tailed:
            y = np.exp(np.linspace(0.0, 7.0, len(tr_uids)))
        if zero_inflated:
            y = np.where(np.arange(len(tr_uids)) % 4 == 0, 0.0, y)
    train_table = Table(
        df=pd.DataFrame({"uid": tr_uids, "ts": tr_times, "y": y}),
        fkey_col_to_pkey_table={"uid": "users"},
        pkey_col=None,
        time_col="ts",
    )
    eval_table = Table(
        df=pd.DataFrame({"uid": uids[:12], "ts": pd.to_datetime(["2023-04-01"] * 12)}),
        fkey_col_to_pkey_table={"uid": "users"},
        pkey_col=None,
        time_col="ts",
    )
    task_attrs: dict[str, Any] = {
        "entity_col": "uid",
        "entity_table": "users",
        "time_col": "ts",
        "target_col": "y",
        "task_type": task_type,
        "timedelta": pd.Timedelta(days=7),
    }
    if with_dataset:
        task_attrs["dataset"] = SimpleNamespace(
            val_timestamp=pd.Timestamp("2023-04-01"),
            test_timestamp=pd.Timestamp("2023-05-01"),
        )
    return SimpleNamespace(**task_attrs), db, train_table, eval_table


def test__registry__toqan_ds_lightgbm__registers_single_fixed_config() -> None:
    assert registry.get("toqan-ds-lightgbm") is ToqanDSLightGBMModel
    assert ToqanDSLightGBMModel.refit_on_full_data is True
    assert ToqanDSLightGBMModel.supported_task_types == frozenset(
        {TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION}
    )
    space = resolve_search_space(
        registry.search_space_for(ToqanDSLightGBMModel),
        TaskStats(num_train_nodes=100),
    )
    assert space is TOQAN_DS_SPACE
    assert space.is_tunable is False
    assert space.default_overrides == TOQAN_DS_DEFAULTS
    for n_trials in (0, 1, 10):
        assert space.configs(n_trials=n_trials, seed=0) == [TOQAN_DS_DEFAULTS]
        assert plan_configs(space, n_trials=n_trials, seed=0) == [
            ("default", TOQAN_DS_DEFAULTS)
        ]


def test__registry__toqan_ds_kumo__registers_single_fixed_config() -> None:
    assert registry.get("toqan-ds-kumo") is ToqanDSKumoModel
    assert ToqanDSKumoModel.refit_on_full_data is True
    assert ToqanDSKumoModel.supported_task_types == frozenset(
        {TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION}
    )
    space = resolve_search_space(
        registry.search_space_for(ToqanDSKumoModel),
        TaskStats(num_train_nodes=100),
    )
    assert space is TOQAN_DS_KUMO_SPACE
    assert space.is_tunable is False
    assert TOQAN_DS_KUMO_DEFAULTS == {
        "use_outcome_history": True,
        "use_text": True,
    }
    assert space.default_overrides == TOQAN_DS_KUMO_DEFAULTS
    for n_trials in (0, 1, 10):
        assert space.configs(n_trials=n_trials, seed=0) == [TOQAN_DS_KUMO_DEFAULTS]
        assert plan_configs(space, n_trials=n_trials, seed=0) == [
            ("default", TOQAN_DS_KUMO_DEFAULTS)
        ]


def test__temporal_es_split__handles_temporal_row_order_stratified_and_tiny() -> None:
    # Tiny tables fall back to None.
    assert (
        model_module._make_temporal_es_split(
            np.arange(80, dtype=np.int64),
            np.tile([0.0, 1.0], 40),
            is_binary=True,
            val_frac=0.15,
            seed=0,
        )
        is None
    )

    # Temporal split holds out the chronologically latest 15% of rows.
    ts = np.arange(200, 0, -1, dtype=np.int64)
    y_bin = np.tile([0.0, 1.0], 100)
    split = model_module._make_temporal_es_split(
        ts, y_bin, is_binary=True, val_frac=0.15, seed=0
    )
    assert split is not None
    tr_idx, va_idx = split
    assert len(tr_idx) == 170 and len(va_idx) == 30
    assert int(ts[tr_idx].max()) < int(ts[va_idx].min())

    # Without timestamps, falls back to row order.
    split_row = model_module._make_temporal_es_split(
        None, np.linspace(0.0, 1.0, 200), is_binary=False, val_frac=0.15, seed=0
    )
    assert split_row is not None
    np.testing.assert_array_equal(split_row[1], np.arange(170, 200))

    # Temporal tail with a single binary class falls back to a stratified split.
    ts_asc = np.arange(200, dtype=np.int64)
    y_tail_zero = np.zeros(200, dtype=np.float64)
    y_tail_zero[:50] = 1.0
    split_strat = model_module._make_temporal_es_split(
        ts_asc, y_tail_zero, is_binary=True, val_frac=0.15, seed=7
    )
    assert split_strat is not None
    assert len(np.unique(y_tail_zero[split_strat[0]])) == 2
    assert len(np.unique(y_tail_zero[split_strat[1]])) == 2

    # Single-class degenerate target returns None.
    assert (
        model_module._make_temporal_es_split(
            ts_asc,
            np.zeros(200, dtype=np.float64),
            is_binary=True,
            val_frac=0.15,
            seed=0,
        )
        is None
    )


def test__import__models_toqan_ds__keeps_optional_backends_lazy() -> None:
    code = (
        "import sys; import relarena.models.toqan_ds; "
        "assert 'toqan_ds' not in sys.modules; "
        "assert 'lightgbm' not in sys.modules; "
        "assert 'sdm' not in sys.modules; "
        "assert 'sentence_transformers' not in sys.modules"
    )
    subprocess.run([sys.executable, "-c", code], check=True)


def test__hurdle__deterministic_head_selection__matches_target_profile() -> None:
    y_signed = np.linspace(-5.0, 5.0, 100)
    assert select_deterministic_regression_head(y_signed) == ("direct_raw", None)

    y_heavy = np.exp(np.linspace(0.0, 6.0, 100))
    assert select_deterministic_regression_head(y_heavy) == ("direct_log1p", 0.0)

    y_zi_raw = np.concatenate([np.zeros(30), np.linspace(1.0, 5.0, 70)])
    assert select_deterministic_regression_head(y_zi_raw) == ("hurdle_raw", 0.0)

    y_zi_heavy = np.concatenate([np.zeros(30), np.exp(np.linspace(0.0, 6.0, 70))])
    assert select_deterministic_regression_head(y_zi_heavy) == ("hurdle_log1p", 0.0)

    q_grid = np.linspace(0.01, 0.99, 99)
    cond_q = np.tile(q_grid * 100.0, (3, 1))
    p_pos = np.array([0.2, 0.5, 0.8])
    preds = hurdle_mae_from_quantiles(p_pos, cond_q, q_grid=q_grid)
    assert preds[0] == 0.0
    assert preds[1] == 0.0
    np.testing.assert_allclose(preds[2], 37.5, atol=1e-6)

    inv = invert_log1p_quantiles(np.log1p(np.array([[0.0, 10.0]])))
    np.testing.assert_allclose(inv, [[0.0, 10.0]], atol=1e-6)


def test__kumo_sampling__imbalanced_and_recency__is_deterministic() -> None:
    pool = np.arange(1000, dtype=np.int64)
    y_imb = np.zeros(1000, dtype=np.float64)
    y_imb[:50] = 1.0
    idx_a = sample_context_indices(
        pool, max_rows=200, bag_idx=0, y_pool=y_imb, balance_imbalanced=True
    )
    idx_b = sample_context_indices(
        pool, max_rows=200, bag_idx=0, y_pool=y_imb, balance_imbalanced=True
    )
    np.testing.assert_array_equal(idx_a, idx_b)
    assert len(idx_a) == 200
    assert int(np.sum(y_imb[idx_a] > 0.5)) == 50

    shifted = apply_bayes_prior_shift(
        np.array([0.5, 0.8]), natural_pos_rate=0.05, context_pos_rate=0.25
    )
    assert shifted[0] < 0.5 and shifted[1] > shifted[0]

    ts = np.arange(1000, dtype=np.int64)
    rec = sample_context_indices(
        pool, max_rows=100, bag_idx=1, timestamps=ts, recency_bag=True
    )
    assert len(rec) == 100
    assert int(np.sum(rec >= 950)) >= 50


@pytest.mark.parametrize(
    ("task_type", "use_oh", "preprocess_fm"),
    [
        (TaskType.BINARY_CLASSIFICATION, True, False),
        (TaskType.BINARY_CLASSIFICATION, False, True),
        (TaskType.REGRESSION, True, False),
        (TaskType.REGRESSION, False, True),
    ],
)
def test__fit_predict__synthetic_relational_db__matches_contract(
    task_type: TaskType,
    use_oh: bool,
    preprocess_fm: bool,
) -> None:
    pytest.importorskip("toqan_ds")
    pytest.importorskip("lightgbm")
    task, db, train_table, eval_table = _synthetic_task(task_type=task_type)
    cfg = {
        "use_outcome_history": use_oh,
        "use_text": False,
        "preprocess_fm": preprocess_fm,
        "n_estimators": 20,
        "threads": 1,
    }
    model = ToqanDSLightGBMModel(cfg)
    model.fit(task, db, train_table, None, seed=7)
    preds = model.predict(task, db, eval_table)

    assert preds.shape == (len(eval_table.df),)
    assert np.all(np.isfinite(preds))
    if task_type == TaskType.BINARY_CLASSIFICATION:
        assert float(preds.min()) >= 0.0 and float(preds.max()) <= 1.0

    model_repeat = ToqanDSLightGBMModel(cfg)
    model_repeat.fit(task, db, train_table, None, seed=7)
    np.testing.assert_allclose(preds, model_repeat.predict(task, db, eval_table))


def test__fit_predict__without_dataset_and_with_tfidf_text__succeeds() -> None:
    pytest.importorskip("toqan_ds")
    pytest.importorskip("lightgbm")
    task, db, train_table, eval_table = _synthetic_task(
        task_type=TaskType.REGRESSION, with_dataset=False, with_text=True
    )
    model = ToqanDSLightGBMModel(
        {
            "use_outcome_history": True,
            "use_text": True,
            "text_backend": "tfidf",
            "n_estimators": 15,
            "threads": 1,
        }
    )
    model.fit(task, db, train_table, None, seed=0)
    preds = model.predict(task, db, eval_table)
    assert preds.shape == (len(eval_table.df),)
    assert np.all(np.isfinite(preds))

    empty_table = Table(
        df=eval_table.df.iloc[:0].copy(),
        fkey_col_to_pkey_table=dict(eval_table.fkey_col_to_pkey_table),
        pkey_col=eval_table.pkey_col,
        time_col=eval_table.time_col,
    )
    assert model.predict(task, db, empty_table).shape == (0,)


@pytest.mark.parametrize(
    ("task_type", "zero_inflated", "heavy_tailed", "expected_head"),
    [
        (TaskType.BINARY_CLASSIFICATION, False, False, "direct_raw"),
        (TaskType.REGRESSION, False, False, "direct_raw"),
        (TaskType.REGRESSION, False, True, "direct_log1p"),
        (TaskType.REGRESSION, True, False, "hurdle_raw"),
        (TaskType.REGRESSION, True, True, "hurdle_log1p"),
    ],
)
def test__fit_predict__toqan_ds_kumo_mocked_backend__matches_contract(
    monkeypatch: pytest.MonkeyPatch,
    task_type: TaskType,
    zero_inflated: bool,
    heavy_tailed: bool,
    expected_head: str,
) -> None:
    pytest.importorskip("toqan_ds")
    task, db, train_table, eval_table = _synthetic_task(
        task_type=task_type,
        n_entities=40,
        zero_inflated=zero_inflated,
        heavy_tailed=heavy_tailed,
    )

    loaded_tasks: list[str] = []

    def fake_load(task_name: str, **kwargs: Any) -> SimpleNamespace:
        loaded_tasks.append(task_name)
        return SimpleNamespace(task_name=task_name, kwargs=kwargs)

    def fake_ensemble(
        x: pd.DataFrame,
        y: np.ndarray,
        pool_mask: np.ndarray,
        query_mask: np.ndarray,
        *,
        kind: str,
        kumo_model: Any,
        config: Any,
        timestamps: np.ndarray | None = None,
        return_quantiles: bool = False,
        preprocessor: Any | None = None,
    ) -> np.ndarray:
        del timestamps, kumo_model, config
        n_qry = int(np.sum(query_mask))
        if preprocessor is not None:
            x_ctx = preprocessor.transform(x.loc[pool_mask].reset_index(drop=True))
            x_qry = preprocessor.transform(x.loc[query_mask].reset_index(drop=True))
            assert list(x_ctx.columns) == list(x_qry.columns)
            assert x_qry.shape[0] == n_qry
        if kind == "binary":
            return np.linspace(0.1, 0.9, n_qry, dtype=np.float64)
        base = float(np.median(y[pool_mask]))
        if return_quantiles:
            grid = np.linspace(0.5, 1.5, 999, dtype=np.float64)
            return np.outer(np.full(n_qry, max(base, 0.1)), grid)
        return np.full(n_qry, base, dtype=np.float64)

    monkeypatch.setattr(model_module, "load_kumo_model", fake_load)
    monkeypatch.setattr(model_module, "fit_predict_kumo_ensemble", fake_ensemble)

    model = ToqanDSKumoModel(
        {
            "use_outcome_history": True,
            "use_text": False,
            "num_estimators": 2,
            "n_bags": 1,
            "threads": 1,
            "device": "cpu",
        }
    )
    model.fit(task, db, train_table, None, seed=7)
    assert model._reg_head == expected_head

    preds = model.predict(task, db, eval_table)
    assert preds.shape == (len(eval_table.df),)
    assert np.all(np.isfinite(preds))
    if task_type == TaskType.BINARY_CLASSIFICATION:
        assert loaded_tasks == ["classification"]
        assert float(preds.min()) >= 0.0 and float(preds.max()) <= 1.0
    elif expected_head.startswith("hurdle_"):
        assert loaded_tasks == ["classification", "regression"]
        assert float(preds.min()) >= 0.0
    else:
        assert loaded_tasks == ["regression"]
        assert float(preds.min()) >= 0.0

    empty_table = Table(
        df=eval_table.df.iloc[:0].copy(),
        fkey_col_to_pkey_table=dict(eval_table.fkey_col_to_pkey_table),
        pkey_col=eval_table.pkey_col,
        time_col=eval_table.time_col,
    )
    assert model.predict(task, db, empty_table).shape == (0,)


@pytest.mark.parametrize(
    "task_type", [TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION]
)
def test__fit_predict__lightgbm_temporal_early_stopping__stops_and_refits_full_train(
    task_type: TaskType,
) -> None:
    pytest.importorskip("toqan_ds")
    pytest.importorskip("lightgbm")
    # n_entities=80 -> 160 training rows (>= 100), activating the 15% temporal ES split.
    task, db, train_table, eval_table = _synthetic_task(
        task_type=task_type, n_entities=80
    )
    model = ToqanDSLightGBMModel(
        {
            "use_outcome_history": True,
            "use_text": False,
            "n_estimators": 2000,
            "early_stopping_rounds": 25,
            "threads": 1,
        }
    )
    model.fit(task, db, train_table, None, seed=0)
    assert 1 <= model._best_iteration < 2000
    assert model._fitted.booster.num_trees() == model._best_iteration
    preds = model.predict(task, db, eval_table)
    assert preds.shape == (len(eval_table.df),)
    assert np.all(np.isfinite(preds))


def test__fit_predict__lightgbm_tiny_table__falls_back_cleanly(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pytest.importorskip("toqan_ds")
    pytest.importorskip("lightgbm")
    # n_entities=20 -> 40 training rows (< 100), using fallback_n_estimators.
    task, db, train_table, eval_table = _synthetic_task(
        task_type=TaskType.BINARY_CLASSIFICATION, n_entities=20
    )
    seen_rounds: list[int] = []
    real_fit_lgb = model_module.fit_lgb

    def spy_fit_lgb(*args: Any, **kwargs: Any) -> Any:
        seen_rounds.append(int(kwargs["num_boost_round"]))
        return real_fit_lgb(*args, **kwargs)

    monkeypatch.setattr(model_module, "fit_lgb", spy_fit_lgb)
    model = ToqanDSLightGBMModel(
        {
            "use_outcome_history": True,
            "use_text": False,
            "n_estimators": 2000,
            "fallback_n_estimators": 35,
            "threads": 1,
        }
    )
    model.fit(task, db, train_table, None, seed=0)
    assert model._best_iteration == 35
    assert seen_rounds == [35]
    preds = model.predict(task, db, eval_table)
    assert preds.shape == (len(eval_table.df),)
    assert np.all(np.isfinite(preds))
