"""Registration, cache, and harness-call tests for ``rdblearn-2026-12-04``."""

from __future__ import annotations

import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from relbench.base import Database, Table, TaskType

from relarena.models.rdblearn_20261204 import (
    RDBLEARN_HOPKEEPER_SPACE,
    RDBLearnHopkeeperModel,
)
from relarena.models.rdblearn_20261204.features import HOPS, cached_matrix, matrix_key
from relarena.models.rdblearn_20261204.model import prediction_settings
from relarena.models.rdblearn_20261204.warm_cache import warm_hopkeeper_cache
from relarena_core.cache import CacheConfig, CacheMiss
from relarena_core.registry import registry


def _table(with_target: bool = True) -> Table:
    values: dict[str, Any] = {
        "user_id": ["a", "b"],
        "date": pd.to_datetime(["2020-01-01", "2020-02-01"]),
    }
    if with_target:
        values["y"] = [0, 1]
    return Table(
        df=pd.DataFrame(values),
        fkey_col_to_pkey_table={},
        pkey_col=None,
        time_col="date",
    )


def _task() -> SimpleNamespace:
    return SimpleNamespace(
        task_type=TaskType.BINARY_CLASSIFICATION,
        target_col="y",
        entity_col="user_id",
        entity_table="users",
        time_col="date",
    )


def _db() -> Database:
    users = Table(
        df=pd.DataFrame({"user_id": ["a", "b"], "age": [1, 2]}),
        fkey_col_to_pkey_table={},
        pkey_col="user_id",
        time_col=None,
    )
    return Database(table_dict={"users": users})


def test_registered_on_the_harness_contract() -> None:
    assert registry.get("rdblearn-2026-12-04") is RDBLearnHopkeeperModel
    assert registry.kind("rdblearn-2026-12-04") == "model"
    assert registry.search_space("rdblearn-2026-12-04") is RDBLEARN_HOPKEEPER_SPACE
    assert RDBLearnHopkeeperModel.refit_on_full_data is True
    default = RDBLEARN_HOPKEEPER_SPACE.default_overrides
    assert default == {"max_depth": 4, "feature_source": "collector"}
    depths = [row["max_depth"] for row in RDBLEARN_HOPKEEPER_SPACE.fixed_grid]
    assert depths == [4, 2, 3]
    assert {row["feature_source"] for row in RDBLEARN_HOPKEEPER_SPACE.fixed_grid} == {
        "collector"
    }


def test_import_does_not_load_rdblearn() -> None:
    code = """
import sys
import relarena.models.rdblearn_20261204 as submission
assert submission.RDBLearnHopkeeperModel.name == "rdblearn-2026-12-04"
for name in ("rdblearn", "hopkeeper", "fastdfs", "tabpfn"):
    assert name not in sys.modules, name
"""
    subprocess.run([sys.executable, "-c", code], check=True)


def test_fit_passes_the_hopkeeper_recipe_and_caches_the_matrix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    built = {"n": 0}

    class FakeEst:
        classes_ = np.array([0, 1])

        def __init__(self, task_type: str, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.task_type = task_type
            self.feature_cache = kwargs["feature_cache"]

        def fit(self, *args: Any, **kwargs: Any) -> "FakeEst":
            self.fit_args = args
            self.fit_kwargs = kwargs
            self.matrix = self.feature_cache(lambda: _matrix(built))
            return self

        def predict_proba(self, frame: pd.DataFrame) -> np.ndarray:
            self.matrix = self.feature_cache(lambda: _matrix(built))
            positive = np.full(len(frame), 0.75)
            return np.column_stack([np.full(len(frame), 0.25), positive])

    api = SimpleNamespace(
        DEFAULT_MODEL="tabpfn-v3.5",
        DEFAULT_RECENCY_WINDOW=800_000,
        RelBenchV1Estimator=FakeEst,
        database_to_rdb=lambda db, name: ("rdb", name, db),
        default_device=lambda: "cpu",
        key_mappings_for_task=lambda task, db: {"user_id": "users.user_id"},
        label_frame=lambda df, entity: df.copy(),
    )
    monkeypatch.setattr(
        "relarena.models.rdblearn_20261204.model.load_rdblearn", lambda: api
    )
    cache = CacheConfig(directory=tmp_path, on_miss="fill")
    task = _task()
    db = _db()
    train = _table()
    model = RDBLearnHopkeeperModel(
        {"max_depth": 4, "feature_source": "collector"},
        cache=cache,
        run_identity=SimpleNamespace(
            dataset="rel-f1",
            task="driver-dnf",
            dataset_fingerprint=None,
            task_fingerprint=None,
            phase="inner",
            data_version=None,
        ),
    )
    model.fit(task, db, train, None, seed=7, time_limit=30)
    assert model.estimator_.kwargs["raw_dtypes"] is True
    assert model.estimator_.kwargs["feature_source"] == "collector"
    assert model.estimator_.kwargs["hub"] is False
    assert model.estimator_.kwargs["period"] is False
    assert model.estimator_.kwargs["cache_max_depth"] == 4
    assert model.estimator_.kwargs["model_params"]["fit_mode"] == "fit_preprocessors"
    assert type(model.estimator_) is FakeEst
    assert built["n"] == 1

    again = RDBLearnHopkeeperModel(
        {"max_depth": 4, "feature_source": "collector"},
        cache=cache,
        run_identity=model.run_identity,
    )
    again.fit(task, db, train, None, seed=7)
    assert built["n"] == 1

    empty = CacheConfig(directory=tmp_path / "missing", on_miss="raise")
    missed = RDBLearnHopkeeperModel(
        {"max_depth": 4, "feature_source": "collector"},
        cache=empty,
        run_identity=model.run_identity,
    )
    with pytest.raises(CacheMiss):
        missed.fit(task, db, train, None, seed=7)


def test_matrix_key_changes_with_history() -> None:
    task = _task()
    db = _db()
    train = _table()
    longer = _table()
    longer.df = pd.concat([train.df, train.df], ignore_index=True)
    identity = SimpleNamespace(
        dataset="rel-f1",
        task="driver-dnf",
        dataset_fingerprint=None,
        task_fingerprint=None,
        phase="inner",
        data_version=None,
    )
    assert matrix_key(task, db, train, train, 4, identity) != matrix_key(
        task, db, train, longer, 4, identity
    )


def test_warmer_requires_a_fill_cache(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="on_miss='fill'"):
        warm_hopkeeper_cache(
            SimpleNamespace(),
            CacheConfig(directory=tmp_path, on_miss="raise"),
        )


def test_warmer_writes_every_hop_from_one_pass(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from relarena.models.rdblearn_20261204.warm_cache import _Labels

    calls: list[tuple[int, int]] = []

    def prepare(source: Any, anchors: Table, history: Table) -> _Labels:
        del source, anchors, history
        frame = pd.DataFrame({"row": [0, 1]})
        return _Labels(frame=frame, past=frame, aggregators=("count",))

    def matrix(
        source: Any, db: Database, prepared: _Labels, depth: int, token: int
    ) -> pd.DataFrame:
        del source, db, prepared
        calls.append((token, depth))
        return pd.DataFrame({f"h{depth}": [1.0, 2.0]})

    monkeypatch.setattr(
        "relarena.models.rdblearn_20261204.warm_cache._prepare", prepare
    )
    monkeypatch.setattr(
        "relarena.models.rdblearn_20261204.warm_cache._matrix_at_depth", matrix
    )
    task = _task()
    db = _db()
    train, val, test = _table(), _table(), _table()
    val.df = val.df.copy()
    val.df["user_id"] = ["e", "f"]
    test.df = test.df.copy()
    test.df["user_id"] = ["c", "d"]
    inner = SimpleNamespace(db_state=db, train_table=train, eval_table=val)
    outer = SimpleNamespace(
        db_state=db, train_table=train, eval_table=test, val_table=val
    )

    def identity(phase: str) -> SimpleNamespace:
        return SimpleNamespace(
            dataset="rel-f1",
            task="driver-dnf",
            dataset_fingerprint=None,
            task_fingerprint=None,
            phase=phase,
            data_version=None,
        )

    source = SimpleNamespace(
        task=task,
        inner_split=lambda: inner,
        outer_split=lambda: outer,
        run_identity=identity,
    )
    warm_hopkeeper_cache(source, CacheConfig(directory=tmp_path, on_miss="fill"))

    grouped: dict[int, list[int]] = {}
    for token, depth in calls:
        grouped.setdefault(token, []).append(depth)
    assert len(grouped) == 6
    assert all(depths == list(HOPS) for depths in grouped.values())

    stored = CacheConfig(directory=tmp_path, on_miss="raise")
    for depth in HOPS:
        key = matrix_key(task, db, train, train, depth, identity("inner"))
        loaded = cached_matrix(stored, key, lambda: pytest.fail("cache miss"))
        assert list(loaded.columns) == [f"h{depth}"]


def test_prediction_settings_default_and_local_override(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.delenv("RDBLEARN_FIT_MODE", raising=False)
    monkeypatch.delenv("RDBLEARN_PREDICT_BATCH_SIZE", raising=False)
    assert prediction_settings({}) == ("fit_preprocessors", None)
    assert prediction_settings({"fit_mode": "fit_with_cache", "predict_batch_size": 5000}) == (
        "fit_with_cache",
        5000,
    )
    monkeypatch.setenv("RDBLEARN_FIT_MODE", "fit_with_cache")
    monkeypatch.setenv("RDBLEARN_PREDICT_BATCH_SIZE", "5000")
    assert prediction_settings({"fit_mode": "fit_preprocessors"}) == ("fit_with_cache", 5000)
    monkeypatch.setenv("RDBLEARN_FIT_MODE", "low_memory")
    with pytest.raises(ValueError, match="fit_mode"):
        prediction_settings({})


def _matrix(built: dict[str, int]) -> pd.DataFrame:
    built["n"] += 1
    return pd.DataFrame({"qty": [1.0, 2.0]})
