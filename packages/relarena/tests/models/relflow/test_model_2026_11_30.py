"""relflow-2026-11-30: one frozen, packaged default per size tier."""

from __future__ import annotations

import importlib.util

import numpy as np
import pandas as pd
import pytest
from relbench.base import Table, TaskType

from relarena.models.relflow import RelFlow20261130Model
from relarena.models.relflow.model import search_space_2026_11_30
from relarena_core.registry import registry
from relarena_core.search_space import TaskStats

from .test_model import fixture


def test__registry__dated_name_and_latest_alias__resolve_to_model() -> None:
    assert registry.get("relflow-2026-11-30") is RelFlow20261130Model
    assert registry.get("relflow-latest") is RelFlow20261130Model


@pytest.mark.parametrize(
    "rows,tier",
    [
        (1, "small"),
        (19_999, "small"),
        (20_000, "medium"),
        (499_999, "medium"),
        (500_000, "large"),
    ],
)
def test__space__training_rows__freezes_packaged_tier_default(
    rows: int, tier: str
) -> None:
    space = search_space_2026_11_30(TaskStats(rows))
    assert not space.is_tunable
    assert space.configs(n_trials=50, seed=0) == [space.default_overrides]
    config = space.default_overrides
    assert config["tier"] == tier
    assert config["training_rows"] == rows
    assert config["schema_version"] == 7


def test__space__small__one_entropy_stop_for_every_task() -> None:
    recipe = search_space_2026_11_30(TaskStats(19_239)).default_overrides["recipe"]
    assert recipe["stop"] == "entropy"
    assert recipe["passes"] == 12
    assert recipe["regression_passes"] is None  # regression stops by the same rule
    assert recipe["bins"] == 48


@pytest.mark.skipif(
    importlib.util.find_spec("relflow") is None, reason="Needs relflow extra"
)
def test__entropies__binary_and_binned__mean_per_row_entropy() -> None:
    from relarena.models.relflow.training import entropies

    flat = np.array([[0.25, 0.25, 0.25, 0.25]] * 3)
    sure = np.array([[1.0, 0.0, 0.0, 0.0]] * 3)
    binned = entropies([flat, sure])
    assert binned[0] == pytest.approx(np.log(4))
    assert binned[1] == pytest.approx(0.0, abs=1e-9)
    assert entropies([np.array([0.5, 0.5])])[0] == pytest.approx(np.log(2))


def test__space__large__budgets_fourteen_hours_per_fit() -> None:
    execution = search_space_2026_11_30(TaskStats(3_386_276)).default_overrides[
        "execution"
    ]
    assert execution["wall_hours"] == 14.0
    assert execution["inner_share"] == 0.35


def test__space__empty_training_set__raises() -> None:
    with pytest.raises(ValueError, match="positive training size"):
        search_space_2026_11_30(TaskStats(0))


@pytest.mark.skipif(
    importlib.util.find_spec("relflow") is None, reason="Needs relflow extra"
)
@pytest.mark.parametrize("kind", [TaskType.REGRESSION, TaskType.BINARY_CLASSIFICATION])
def test__fit_predict__tiny_supplied_database__satisfies_contract(
    kind: TaskType, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("PYTHONHASHSEED", "CUBLAS_WORKSPACE_CONFIG"):
        monkeypatch.delenv(name, raising=False)  # the harness sets neither
    task, db, train = fixture(kind)
    # Every RelBench task carries its horizon and test boundary; outcome histories
    # use both.
    task.timedelta = pd.Timedelta(days=2)
    task.dataset.test_timestamp = pd.Timestamp("2020-01-20")
    space = search_space_2026_11_30(TaskStats(len(train.df)))
    model = RelFlow20261130Model(space.default_overrides)
    model.fit(task, db, train, None, seed=0)
    frame = train.df.iloc[[2, 0, 1, 0]].drop(columns=[task.target_col])
    table = Table(frame, train.fkey_col_to_pkey_table, time_col=train.time_col)
    prediction = model.predict(task, db, table)
    assert prediction.shape == (4,)
    assert np.isfinite(prediction).all()
    # The same entity twice in one batch: equal up to float32 batch arithmetic on CPU.
    assert prediction[1] == pytest.approx(prediction[3], rel=1e-5)
    if kind == TaskType.BINARY_CLASSIFICATION:
        assert np.all((prediction >= 0) & (prediction <= 1))
    empty = Table(frame.iloc[:0], table.fkey_col_to_pkey_table, time_col=table.time_col)
    assert model.predict(task, db, empty).shape == (0,)
