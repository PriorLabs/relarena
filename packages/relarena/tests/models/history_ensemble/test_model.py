from types import SimpleNamespace

import numpy as np
import pandas as pd
import pytest
from relbench.base import Table, TaskType

from relarena.models.history_ensemble import HistoryEnsemble
from relarena.models.history_ensemble.backend import predict_blocks
from relarena.models.history_ensemble.blend import apply_recipe, validated_recipe
from relarena.models.history_ensemble.history import Timeline, label_features, seconds
from relarena.models.history_ensemble.model import task_portfolio
from relarena.tasks import RELBENCH_V1_DATASETS, list_entity_tasks
from relarena_core import InnerSplit, OuterSplit
from relarena_core.identity import RunIdentity
from relarena_core.registry import registry


def test__discovery__registered_as_system() -> None:
    assert registry.get("history-ensemble") is HistoryEnsemble
    assert registry.kind("history-ensemble") == "system"


def test__frozen_portfolio__covers_all_entity_tasks() -> None:
    specs = list_entity_tasks(RELBENCH_V1_DATASETS)
    assert len(specs) == 21
    for spec in specs:
        members = task_portfolio(spec.dataset, spec.task)
        assert 1 <= len(members) <= 4
        assert len(set(members)) == len(members)
        assert all(len(member.split("/")) == 2 for member in members)


def test__history__excludes_future_events_and_unmatured_labels() -> None:
    dates = pd.to_datetime(["2020-01-01", "2020-01-05", "2020-01-08", "2020-01-09"])
    tl = Timeline(np.array([1, 1, 1, 4]), dates)
    q = np.array([1, 1, 4, 0])
    ends = seconds(
        pd.to_datetime(["2020-01-05", "2020-01-07", "2020-01-08", "2020-01-04"])
    )
    view = tl.view(q, ends, [4, 0])
    np.testing.assert_array_equal(view.counts[4], [1, 1, 0, 0])
    np.testing.assert_array_equal(view.counts[0], [2, 2, 0, 0])
    task = SimpleNamespace(
        entity_col="id",
        time_col="time",
        target_col="target",
        timedelta=pd.Timedelta(days=4),
    )
    train = pd.DataFrame({"id": [1, 1], "time": dates[:2], "target": [0.25, 0.875]})
    dest = {}
    label_features(dest, task, train, q, ends, [0])
    np.testing.assert_allclose(
        dest["history_y_last"], [0.25, 0.25, np.nan, np.nan], equal_nan=True
    )


def test__tabpfn__keeps_queries_independent_and_caps_context() -> None:
    class Predict:
        def predict_proba(self, rows: np.ndarray) -> np.ndarray:
            assert rows.shape == (4, 2)
            return np.column_stack([1 - rows[:, 0], rows[:, 0]])

    v = np.array([[0.4, 1.0], [0.6, 0.0], [0.4, 1.0], [0.3, 0.5], [0.2, 0.3]])
    ref = np.array([0.0, 0.0])
    model = Predict()
    p = predict_blocks(model, v, ref, 20, batch=4, binary=True)
    for i in range(len(v)):
        np.testing.assert_array_equal(
            predict_blocks(model, v[i : i + 1], ref, 20, batch=4, binary=True)[0], p[i]
        )
    np.testing.assert_array_equal(
        predict_blocks(model, v[::-1], ref, 20, batch=4, binary=True)[::-1], p
    )
    with pytest.raises(ValueError, match="million"):
        predict_blocks(model, v, ref, 999_997, batch=4, binary=True)


def test__blend__is_invariant_to_validation_order_and_other_queries() -> None:
    task = SimpleNamespace(
        entity_col="id",
        time_col="time",
        target_col="target",
        task_type=TaskType.BINARY_CLASSIFICATION,
    )
    val = pd.DataFrame(
        {
            "id": np.arange(12),
            "time": pd.Timestamp("2020-01-01"),
            "target": np.arange(12) % 2,
        }
    )
    p = np.linspace(0.05, 0.95, 12)
    pred = {"a": p, "b": np.where(val.target == 1, 0.75, 0.25)}
    u = np.ones(len(p))
    recipe = validated_recipe("rel-event", "user-ignore", task, val, pred, u, 0)
    rev = validated_recipe(
        "rel-event",
        "user-ignore",
        task,
        val.iloc[::-1],
        {k: v[::-1] for k, v in pred.items()},
        u,
        0,
    )
    assert recipe == rev
    allpred = apply_recipe("rel-event", "user-ignore", recipe, pred, u)
    single = apply_recipe(
        "rel-event", "user-ignore", recipe, {k: v[6:7] for k, v in pred.items()}, u[:1]
    )
    np.testing.assert_array_equal(single, allpred[6:7])


def test__system__selects_on_inner_and_refits_on_outer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from relarena.models.history_ensemble import model as module
    from relarena.models.history_ensemble import pipeline

    task = SimpleNamespace(
        entity_col="id", time_col="time", target_col="y", task_type=TaskType.REGRESSION
    )

    def table(ids: list[int], anchor: str, labeled: bool) -> Table:
        data = {"id": ids, "time": pd.to_datetime([anchor] * len(ids))}
        if labeled:
            data["y"] = np.array(ids, dtype=float)
        return Table(
            df=pd.DataFrame(data),
            fkey_col_to_pkey_table={"id": "entities"},
            pkey_col=None,
            time_col="time",
        )

    fit = table([0, 1, 2], "2020-01-01", True)
    val = table([0, 1, 2, 3], "2020-02-01", True)
    query = table([3, 1], "2020-03-01", False)
    db1 = object()
    db2 = object()
    calls = []

    class Phase:
        def __init__(
            self,
            ds: str,
            name: str,
            t: object,
            db: object,
            train: pd.DataFrame,
            q: pd.DataFrame,
            cutoff: pd.Timestamp,
            seed: int,
        ) -> None:
            calls.append((db, train["y"].tolist(), cutoff))
            assert list(q) == ["id", "time"]
            self.q = q

        def predictions(
            self, keys: list[str]
        ) -> tuple[dict[str, np.ndarray], np.ndarray]:
            return {k: self.q["id"].to_numpy(dtype=float) for k in keys}, np.ones(
                len(self.q)
            )

    monkeypatch.setattr(pipeline, "Phase", Phase)
    monkeypatch.setattr(module, "task_portfolio", lambda ds, name: ["v1/cat"])
    inner = InnerSplit(db1, pd.Timestamp("2020-02-01"), fit, val, val)
    outer = OuterSplit(db2, pd.Timestamp("2020-03-01"), fit, query, val)
    system = HistoryEnsemble(
        run_identity=RunIdentity("rel-stack", None, "post-votes", None)
    )
    out = system.run(task, inner_split=inner, outer_split=outer, seed=0)
    np.testing.assert_array_equal(out, [3, 1])
    assert calls == [
        (db1, [0.0, 1.0, 2.0], inner.cutoff),
        (db2, [0.0, 1.0, 2.0, 0.0, 1.0, 2.0, 3.0], outer.cutoff),
    ]
