"""Exercise the optimized system contract with a real masked export."""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
from relbench.base import Database, Table, TaskType

from relarena.models.kurversc import KurveRSC20261226System
from relarena_core import InnerSplit, OuterSplit, RunIdentity
from relarena_core.registry import registry


@pytest.mark.parametrize("name", ["kurversc-2026-12-26", "kurversc-latest"])
def test__optimized__registered_as_dated_system(name: str) -> None:
    assert registry.resolve(name) == "kurversc-2026-12-26"
    assert registry.get(name) is KurveRSC20261226System
    assert registry.kind(name) == "system"
    with pytest.raises(TypeError, match="no harness search space"):
        registry.search_space(name)


@pytest.fixture
def splits() -> tuple[SimpleNamespace, InnerSplit, OuterSplit]:
    task = SimpleNamespace(
        entity_table="accounts",
        entity_col="account",
        time_col="asof",
        target_col="amount",
        timedelta=pd.Timedelta(days=1),
        task_type=TaskType.BINARY_CLASSIFICATION,
    )

    def labels(day: int, *, masked: bool = False) -> Table:
        df = pd.DataFrame({"account": [9, 2], "asof": pd.Timestamp(2020, 1, day)})
        if not masked:
            df["amount"] = [0, 1]
        return Table(df, {"account": "accounts"}, time_col="asof")

    def snapshot(day: int) -> Database:
        frame = pd.DataFrame({"id": [2, 9], "created": pd.Timestamp(2019, 1, day)})
        return Database({"accounts": Table(frame, {}, "id", "created")})

    train, val, query = labels(1), labels(2), labels(3, masked=True)
    inner = InnerSplit(snapshot(1), pd.Timestamp(2020, 1, 2), train, val, val)
    outer = OuterSplit(snapshot(2), pd.Timestamp(2020, 1, 3), train, query, val)
    return task, inner, outer


@pytest.mark.parametrize("kind", ["classification", "regression"])
def test__optimized__exports_distinct_snapshots_and_aligns_keys(
    splits: tuple, monkeypatch: pytest.MonkeyPatch, kind: str, tmp_path: Path
) -> None:
    pytest.importorskip("kurversc.inductive")
    import pyarrow.parquet as pq

    task, inner, outer = splits
    if kind == "regression":
        task.task_type = TaskType.REGRESSION
    values = [0.8, 0.2] if kind == "classification" else [-1.0, 4.0]
    monkeypatch.setenv("KURVERSC_HISTORY_DIR", "untrusted")
    monkeypatch.setenv("KURVERSC_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setenv("KURVERSC_AUDIT_DIR", str(tmp_path))
    inner.train_table.fkey_col_to_pkey_table = {"account": "placeholder"}
    outputs = []

    def worker(cmd: list[str], **kwargs: Any) -> None:
        assert kwargs["check"] and 0 < kwargs["timeout"] <= 60
        assert "KURVERSC_HISTORY_DIR" not in kwargs["env"]
        assert cmd[:3] == [sys.executable, "-m", "kurversc.inductive"]
        assert cmd[7:] == [
            "--model-backend",
            system.model_backend,
            "--threads",
            "4",
            "--memory",
            "20GiB",
        ]
        manifest = Path(cmd[cmd.index("--context") + 1])
        assert Path(kwargs["env"]["TMPDIR"]) == manifest.parent.parent
        assert manifest.parent.parent.parent == tmp_path
        data = json.loads(manifest.read_text())
        assert data["definition"]["kind"] == kind
        assert data["heldout_targets_present"] is False
        assert (data["dataset"], data["task"]) == ("database", "prediction")
        for phase, split in [("inner", inner), ("outer", outer)]:
            path = manifest.parent / phase / "db/table0.parquet"
            meta = pq.read_schema(path).metadata
            assert json.loads(meta[b"cutoff_boundary"]) == "strict"
            assert json.loads(meta[b"available_col"]) == "created"
            pd.testing.assert_frame_equal(
                pd.read_parquet(path), split.db_state.table_dict["accounts"].df
            )
        query = pd.read_parquet(manifest.parent / "outer/eval_table.parquet")
        assert task.target_col not in query
        dest = Path(cmd[cmd.index("--output") + 1])
        dest.mkdir()
        for name in ("selection.json", "portable-results.json"):
            (dest / name).write_text("{}")
        outputs.append(dest)
        query.assign(prediction=values).iloc[::-1].to_parquet(
            dest / "predictions.parquet", index=False
        )

    monkeypatch.setattr(subprocess, "run", worker)
    system = KurveRSC20261226System(
        run_identity=RunIdentity("ledger", None, "forecast", None)
    )
    actual = system.run(
        task, inner_split=inner, outer_split=outer, seed=0, time_limit=60
    )
    np.testing.assert_array_equal(actual, values)
    assert not outputs[0].exists()
    [audit] = tmp_path.iterdir()
    assert {file.name for file in audit.iterdir()} == {
        "selection.json",
        "portable-results.json",
        "predictions.parquet",
    }
    assert inner.train_table.fkey_col_to_pkey_table == {"account": "placeholder"}
    assert not hasattr(inner.db_state.table_dict["accounts"], "cutoff_boundary")
    assert not hasattr(outer.eval_table, "cutoff_boundary")


def test__optimized__rejects_unsupported_inputs_before_fitting(
    splits: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, inner, outer = splits
    system = KurveRSC20261226System()
    with monkeypatch.context() as missing:
        missing.setitem(sys.modules, "kurversc", None)
        with pytest.raises(ImportError, match="uv sync --extra kurversc"):
            system.run(task, inner_split=inner, outer_split=outer, seed=0)
    pytest.importorskip("kurversc.inductive")
    with pytest.raises(ValueError, match="seed 0"):
        system.run(task, inner_split=inner, outer_split=outer, seed=1)
    with pytest.raises(TimeoutError):
        system.run(task, inner_split=inner, outer_split=outer, seed=0, time_limit=0)
    outer.eval_table.df[task.target_col] = [1, 0]
    with pytest.raises(ValueError, match="held-out target"):
        system.run(task, inner_split=inner, outer_split=outer, seed=0)


def test__optimized__local_learner_is_separate() -> None:
    from relarena.models.kurversc import system_with_learner

    with pytest.raises(ValueError):
        system_with_learner("")
    custom = system_with_learner("sklearn")
    assert custom.model_backend == "sklearn"
    assert custom.name != KurveRSC20261226System.name
    assert KurveRSC20261226System.model_backend == "catboost"


def test__optimized__installed_worker_predicts_masked_requests(
    splits: tuple, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Exercise the installed package in a real subprocess, including its imports."""
    pytest.importorskip("kurversc.inductive")
    task, _, _ = splits
    start = pd.Timestamp("2020-01-01")
    day = pd.Timedelta(days=1)
    ids = np.arange(80)
    accounts = Table(pd.DataFrame({"id": ids, "region": ids % 4}), {}, "id")
    db = Database({"accounts": accounts})

    def labels(days: list[int], *, masked: bool = False) -> Table:
        frame = pd.concat(
            [
                pd.DataFrame(
                    {"account": ids, "asof": start + i * day, "amount": (ids + i) % 2}
                )
                for i in days
            ],
            ignore_index=True,
        )
        if masked:
            frame = frame.drop(columns="amount").iloc[::-1].reset_index(drop=True)
        return Table(frame, {"account": "accounts"}, time_col="asof")

    train, validation = labels([0, 1, 2, 3]), labels([4])
    query = labels([5], masked=True)
    inner = InnerSplit(db, start + 4 * day, train, validation, validation)
    outer = OuterSplit(db, start + 5 * day, train, query, validation)
    monkeypatch.setenv("KURVERSC_SCRATCH_DIR", str(tmp_path))
    monkeypatch.setenv("KURVERSC_AUDIT_DIR", str(tmp_path))
    prediction = KurveRSC20261226System().run(
        task, inner_split=inner, outer_split=outer, seed=0, time_limit=180
    )
    assert prediction.shape == (len(ids),)
    assert ((prediction >= 0) & (prediction <= 1)).all()
    [receipt] = tmp_path.glob("*/portable-results.json")
    info = json.loads(receipt.read_text())
    assert info["heldout_targets_used"] is False
    assert info["stages"]["learner"] == "catboost"
    frame = pd.read_parquet(receipt.with_name("predictions.parquet"))
    aligned = query.df.merge(
        frame, on=["account", "asof"], how="left", validate="one_to_one"
    )
    np.testing.assert_array_equal(prediction, aligned["prediction"])
