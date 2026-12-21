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

from relarena.models.kurversc import KurveRSC20261221System
from relarena_core import InnerSplit, OuterSplit, RunIdentity
from relarena_core.registry import registry


def test__optimized__registered_as_dated_system() -> None:
    assert registry.get("kurversc-2026-12-21") is KurveRSC20261221System
    assert registry.kind("kurversc-2026-12-21") == "system"
    with pytest.raises(TypeError, match="no harness search space"):
        registry.search_space("kurversc-2026-12-21")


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
    splits: tuple, monkeypatch: pytest.MonkeyPatch, kind: str
) -> None:
    pytest.importorskip("kurversc")
    import pyarrow.parquet as pq

    task, inner, outer = splits
    if kind == "regression":
        task.task_type = TaskType.REGRESSION
    values = [0.8, 0.2] if kind == "classification" else [-1.0, 4.0]
    monkeypatch.setenv("KURVERSC_OPTIMIZED", sys.executable)
    monkeypatch.setenv("KURVERSC_HISTORY_DIR", "untrusted")
    outputs = []

    def worker(cmd: list[str], **kwargs: Any) -> None:
        assert kwargs["check"] and 0 < kwargs["timeout"] <= 60
        assert "KURVERSC_HISTORY_DIR" not in kwargs["env"]
        assert cmd[0] == sys.executable
        assert cmd[5:] == [
            "--seed",
            "0",
            "--portable",
            "--model-backend",
            "catboost",
            "--text-ensemble",
            "--context-search",
            "--portable-challengers",
            "--threads",
            "4",
            "--memory",
            "12GiB",
            "--auto-history",
        ]
        manifest = Path(cmd[cmd.index("--context") + 1])
        data = json.loads(manifest.read_text())
        assert data["definition"]["kind"] == kind
        assert data["heldout_targets_present"] is False
        assert (data["dataset"], data["task"]) == ("ledger", "forecast")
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
        outputs.append(dest)
        query.assign(prediction=values).iloc[::-1].to_parquet(
            dest / "predictions.parquet", index=False
        )

    monkeypatch.setattr(subprocess, "run", worker)
    system = KurveRSC20261221System(
        run_identity=RunIdentity("ledger", None, "forecast", None)
    )
    actual = system.run(
        task, inner_split=inner, outer_split=outer, seed=0, time_limit=60
    )
    np.testing.assert_array_equal(actual, values)
    assert not outputs[0].exists()
    assert not hasattr(inner.db_state.table_dict["accounts"], "cutoff_boundary")
    assert not hasattr(outer.eval_table, "cutoff_boundary")


def test__optimized__rejects_unsupported_inputs_before_fitting(
    splits: tuple, monkeypatch: pytest.MonkeyPatch
) -> None:
    task, inner, outer = splits
    system = KurveRSC20261221System()
    with pytest.raises(ValueError, match="seed 0"):
        system.run(task, inner_split=inner, outer_split=outer, seed=1)
    with pytest.raises(TimeoutError):
        system.run(task, inner_split=inner, outer_split=outer, seed=0, time_limit=0)
    monkeypatch.setenv("KURVERSC_OPTIMIZED", "missing-worker-executable")
    with pytest.raises(FileNotFoundError, match="KURVERSC_OPTIMIZED"):
        system.run(task, inner_split=inner, outer_split=outer, seed=0)
    pytest.importorskip("kurversc")
    monkeypatch.setenv("KURVERSC_OPTIMIZED", sys.executable)
    outer.eval_table.df[task.target_col] = [1, 0]
    with pytest.raises(ValueError, match="held-out target"):
        system.run(task, inner_split=inner, outer_split=outer, seed=0)


@pytest.mark.parametrize(
    ("ids", "values", "message"),
    [
        ([2, 2], [0.1, 0.2], "unique request"),
        ([2, 8], [0.1, 0.2], "keys differ"),
        ([2, 9], [0.1, np.nan], "Non-finite"),
        ([2, 9], [0.1, 2.5], "probabilities"),
    ],
)
def test__optimized__rejects_corrupt_predictions(
    splits: tuple, tmp_path: Path, ids: list[int], values: list[float], message: str
) -> None:
    from relarena.models.kurversc.optimized import _aligned_predictions

    task, _, outer = splits
    query = outer.eval_table.df
    query.assign(account=ids, prediction=values).to_parquet(
        tmp_path / "predictions.parquet", index=False
    )
    with pytest.raises(ValueError, match=message):
        _aligned_predictions(task, query, tmp_path)
