"""Single-learner contract across the complete masked worker."""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest
from relbench.base import Database, Table

from relarena.models.kurversc import KurveRSC20261226System, system_with_learner
from relarena_core import InnerSplit, OuterSplit


class _Spy:
    objectives = frozenset({"classification", "regression"})
    bounded_context = False
    max_train_rows = 100
    name = "point-only"

    def __init__(self) -> None:
        self.calls: list[tuple[str, int, list[str]]] = []

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series,
        *,
        kind: str,
        categorical: list[int],
        seed: int,
    ) -> Any:
        assert x.index.equals(pd.RangeIndex(len(x)))
        assert not set(x).intersection({"key", "snapshot", "amount"})
        assert len(x) == len(y)
        self.calls.append((kind, len(x), list(x)))
        point = float(np.mean(y) if kind == "classification" else np.median(y))

        def predict(batch: pd.DataFrame) -> np.ndarray:
            assert batch.index.equals(pd.RangeIndex(len(batch)))
            return np.full(len(batch), point)

        return predict


def test__backend__factory_is_explicit(monkeypatch: pytest.MonkeyPatch) -> None:
    pytest.importorskip("kurversc.fast_graph")
    from relarena.models.kurversc import backend

    spy = _Spy()
    monkeypatch.setattr(
        sys.modules[__name__], "make_adapter", lambda *, threads: spy, raising=False
    )
    assert backend.resolve(f"{__name__}:make_adapter", 2) is spy
    factory = backend.provenance(f"{__name__}:make_adapter")
    assert factory["spec"].endswith(":make_adapter") and factory["sha256"]
    assert backend.resolve("sklearn", 1).name == "sklearn"
    assert backend.context_limit(backend.resolve("tabfm", 1)) == 100
    with pytest.raises(ValueError, match="Unknown model_backend"):
        backend.resolve("not-a-backend", 1)
    with pytest.raises(TypeError, match="named learner"):
        backend.resolve(object(), 1)
    with pytest.raises(ValueError):
        system_with_learner("")
    custom = system_with_learner("sklearn")
    assert custom.model_backend == "sklearn"
    assert custom.name != KurveRSC20261226System.name
    assert KurveRSC20261226System.model_backend == "catboost"


@pytest.mark.parametrize(
    "kind,limited",
    [
        ("classification", False),
        ("regression", False),
        ("classification", True),
        ("regression", True),
    ],
)
def test__backend__point_plugin_owns_all_fits(
    kind: str, limited: bool, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    pytest.importorskip("kurversc.fast_graph")
    from kurversc.task_context import PredictionTask, TaskContext
    from sklearn.linear_model import LogisticRegression, Ridge

    from relarena.models.kurversc import inductive
    from relarena.models.kurversc.optimized import _clocked

    def forbidden(*args: Any, **kwargs: Any) -> None:
        pytest.fail("A different supervised learner was used")

    monkeypatch.setitem(sys.modules, "catboost", None)
    monkeypatch.setattr(LogisticRegression, "fit", forbidden)
    monkeypatch.setattr(Ridge, "fit", forbidden)
    day = pd.Timedelta(days=1)
    start = pd.Timestamp("2020-01-01")
    ids = np.arange(80)
    members = pd.DataFrame(
        {
            "pk": ids,
            "biography": [
                f"Sample training content for group {i % 11 + 10} record {100 + i}"
                for i in ids
            ],
        }
    )
    events = pd.concat(
        [
            pd.DataFrame(
                dict(key=ids, moment=start + (i - 0.5) * day, value=(ids + i) % 11)
            )
            for i in range(6)
        ],
        ignore_index=True,
    )
    db = Database(
        {
            "members": Table(members, {}, "pk"),
            "events": Table(events, {"key": "members"}, time_col="moment"),
        }
    )

    def snapshot(cut: pd.Timestamp) -> Database:
        return Database(
            {k: _clocked(v, source=True) for k, v in db.upto(cut).table_dict.items()}
        )

    def labels(days: list[int], masked: bool = False) -> Table:
        frame = pd.concat(
            [
                pd.DataFrame(
                    dict(
                        key=ids,
                        snapshot=start + i * day,
                        amount=(ids + i) % (2 if kind == "classification" else 5),
                    )
                )
                for i in days
            ],
            ignore_index=True,
        )
        if masked:
            frame = frame.drop(columns="amount")
        return _clocked(Table(frame, {"key": "members"}, time_col="snapshot"))

    train, val, test = labels([0, 1, 2, 3]), labels([4]), labels([5], True)
    inner, outer = start + 4 * day, start + 5 * day
    context = TaskContext.from_protocol_splits(
        task=PredictionTask("members", "key", "snapshot", "amount", day, kind),
        inner_split=InnerSplit(snapshot(inner), inner, train, val, val),
        outer_split=OuterSplit(snapshot(outer), outer, train, test, val),
        dataset_name="database",
    )
    spy = _Spy()
    if limited:
        spy.bounded_context = True
        spy.objectives = frozenset({kind})
    dest = tmp_path / "forecast"
    inductive.run(
        context.export(tmp_path / "context"),
        dest,
        model_backend=spy,
        threads=1,
        memory="1GiB",
    )
    results = json.loads((dest / "portable-results.json").read_text())
    assert results["stages"]["learner_binding"]["name"] == spy.name
    fits = results["timings"]["inner_fits"] + results["timings"]["outer_fits"]
    assert len(fits) == len(spy.calls) and {a["learner"] for a in fits} == {spy.name}
    if limited:
        assert max(n for _, n, _ in spy.calls) == 100
        assert {k for k, _, _ in spy.calls} == {kind}
        assert "histogram" not in results["timings"]["inner_learners"]
        assert "hurdle" not in results["timings"]["inner_learners"]
    else:
        assert any(n == 960 for _, n, _ in spy.calls)
        assert any(n == 400 for _, n, _ in spy.calls)
    assert any("term_0" in cols for _, _, cols in spy.calls)
    assert results["timings"]["inner_learners"]["text"]["learner"] == spy.name
    if kind == "regression" and not limited:
        assert "histogram" in results["timings"]["inner_learners"]
        assert any(t == "classification" for t, _, _ in spy.calls)
    assert np.isfinite(pd.read_parquet(dest / "predictions.parquet").prediction).all()


def test__backend__native_class_order_and_changed_settings() -> None:
    pytest.importorskip("kurversc.fast_graph")
    from relarena.models.kurversc import backend

    class Reverse(_Spy):
        accepts_tree_options = True
        classes_ = np.array([1, 0])

        def fit_objective(self, x: pd.DataFrame, y: Any, **kwargs: Any) -> Any:
            assert x.index.equals(pd.RangeIndex(len(x)))
            return self

        def predict_proba(self, x: pd.DataFrame) -> np.ndarray:
            assert x.index.equals(pd.RangeIndex(len(x)))
            return np.tile([0.75, 0.25], (len(x), 1))

    plugin = Reverse()
    bound = backend.Bound(plugin)
    x = pd.DataFrame({"x": [1.0, 2.0]}, index=[7, 9])
    predict = backend.regularized(bound).fit(
        x, pd.Series([0, 1]), kind="classification", categorical=[], seed=0
    )
    np.testing.assert_array_equal(predict(x), [0.75, 0.75])
    bound.verify()
    plugin.bounded_context = True
    with pytest.raises(ValueError, match="changed"):
        bound.verify()


def test__backend__long_history_reuses_plugin() -> None:
    pytest.importorskip("kurversc.fast_graph")
    from types import SimpleNamespace

    from kurversc import extended_history

    from relarena.models.kurversc import backend

    task = SimpleNamespace(
        entity_col="id",
        time_col="ts",
        target_col="y",
        definition=SimpleNamespace(kind="regression"),
    )
    x = pd.DataFrame({"value": np.arange(18)})
    train = pd.DataFrame({"ts": np.arange(16), "y": np.arange(16)})
    model = _Spy()
    bound = backend.Bound(model)
    plan = extended_history.HistoryPlan(("value",), 16, 5, False)
    values, _ = extended_history.predict_windows(task, x, train, plan, bound)
    assert len(values) == 2 and [n for _, n, _ in model.calls] == [5, 16]
    assert len(bound.fits) == 2
