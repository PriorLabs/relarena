"""Bind a single KurveRSC learner for the entire lifetime of one worker."""

from __future__ import annotations

import hashlib
import inspect
import json
from collections.abc import Callable
from dataclasses import dataclass
from importlib import import_module
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from kurversc import learners


def resolve(spec: Any, threads: int) -> learners.Learner:
    """Accept a learner, a KurveRSC backend name or an installed Python factory."""
    if isinstance(spec, str) and ":" in spec:
        module, factory = spec.split(":", 1)
        if not all(k.isidentifier() for k in [*module.split("."), factory]):
            raise ValueError("Expected an installed module:factory")
        spec = getattr(import_module(module), factory)(threads=threads)
        if isinstance(spec, str):
            raise TypeError("The factory must return a learner instance")
    return learners.resolve(spec, threads=threads)


def provenance(spec: Any) -> dict:
    """Record how the adapter was constructed, including installed factory code."""
    if not isinstance(spec, str):
        return {"kind": "instance"}
    if ":" not in spec:
        return {"kind": "builtin", "spec": spec}
    module, factory = spec.split(":", 1)
    creator = getattr(import_module(module), factory)
    try:
        path = inspect.getsourcefile(creator)
    except TypeError:
        path = None
    digest = None
    if path and Path(path).is_file():
        digest = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    return {"kind": "factory", "spec": spec, "sha256": digest}


def context_limit(learner: learners.Learner) -> int | None:
    """Respect both package and plugin context bounds, including vintage copies."""
    if not learners.bounded(learner):
        return None
    limit = getattr(learner, "max_train_rows", 4000)
    if type(limit) is not int or limit < 6:
        raise ValueError("Need at least two training examples at each of three ages")
    return min(learners.frame_limit(learner, 4000), limit)


def describe(learner: learners.Learner) -> dict:
    """Record the chosen implementation and its declared capabilities."""
    fields = dict(
        name=learner.name,
        implementation=f"{type(learner).__module__}.{type(learner).__qualname__}",
        version=learners.version(learner.name),
        settings=learners.settings(learner)
        if type(learner).__module__.startswith("kurversc.")
        or callable(getattr(learner, "settings", None))
        else {},
        bounded_context=learners.bounded(learner),
        max_train_rows=context_limit(learner),
        objectives=sorted(getattr(learner, "objectives", learners.POINT)),
        native_objectives=callable(getattr(learner, "fit_objective", None)),
        supports_weights=bool(getattr(learner, "supports_weights", False)),
        native_ranking=callable(getattr(learner, "rank_features", None)),
        native_screen=callable(getattr(learner, "fit_screen", None)),
        tree_options=bool(getattr(learner, "accepts_tree_options", False)),
        sources={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in learners.source_files(learner)
        },
    )
    # Snapshot nested settings, even when supplied by a mutable plugin.
    return json.loads(json.dumps(fields, sort_keys=True, allow_nan=False))


def _plain(frame: Any) -> Any:
    if isinstance(frame, (pd.DataFrame, pd.Series)) and not frame.index.equals(
        pd.RangeIndex(len(frame))
    ):
        return frame.reset_index(drop=True)
    return frame


class _Estimator:
    """Apply the same index boundary to native losses and binary reductions."""

    def __init__(self, model: Any, objective: str) -> None:
        """Wrap an already fitted model."""
        self.model = model
        self.objective = objective

    @property
    def classes_(self) -> Any:
        """Keep the native model's probability column order."""
        return self.model.classes_

    def predict(self, x: pd.DataFrame) -> Any:
        """Expose only the request features to a fitted model."""
        return self.model.predict(_plain(x))

    def predict_proba(self, x: pd.DataFrame) -> Any:
        """Handle nonconsecutive subsets of requests in distribution fits."""
        p = self.model.predict_proba(_plain(x))
        if self.objective != "classification":
            return p
        # Binary reductions expect columns for 0 then 1.
        order = np.asarray(getattr(self.model, "classes_", [0, 1]))
        if not np.array_equal(np.sort(order), [0, 1]):
            raise ValueError("Expected two binary classes")
        prob = np.asarray(p, dtype=float)
        if prob.shape != (len(x), 2):
            raise ValueError("Expected two probability columns")
        return prob[:, np.argsort(order)]


class Bound:
    """One adapter per run. Strip row identities and record all training calls."""

    def __init__(self, learner: learners.Learner) -> None:
        """Bind the supplied instance without constructing another learner."""
        self.adapter = learner
        self.binding = describe(learner)
        self.name = learner.name
        self.objectives = frozenset(self.binding["objectives"])
        self.bounded_context = self.binding["bounded_context"]
        self.max_train_rows = self.binding["max_train_rows"]
        self.supports_weights = self.binding["supports_weights"]
        self.accepts_tree_options = self.binding["tree_options"]
        self.fits: list[dict] = []
        if self.binding["native_ranking"]:
            self.rank_features = self._rank

    def verify(self) -> None:
        """Reject a plugin that changed its declared configuration during fitting."""
        if describe(self.adapter) != self.binding:
            raise ValueError(
                "Learner identity, capabilities or settings changed during run"
            )

    def _record(self, role: str, x: pd.DataFrame, kind: str, seed: int) -> None:
        if self.bounded_context and len(x) > self.max_train_rows:
            raise ValueError("Exceeded bounded learner's training limit")
        self.fits.append(
            dict(
                learner=self.name,
                role=role,
                objective=kind,
                rows=len(x),
                columns=x.shape[1],
                seed=seed,
            )
        )

    def _rank(
        self, x: pd.DataFrame, y: pd.Series, *, kind: str, seed: int
    ) -> np.ndarray:
        self._record("ranking", x, kind, seed)
        return self.adapter.rank_features(_plain(x), _plain(y), kind=kind, seed=seed)

    def _point(
        self, method: str, x: pd.DataFrame, y: pd.Series, **options: Any
    ) -> Callable:
        self._record(method, x, options["kind"], options["seed"])
        fit = self.adapter.fit
        if method == "fit_screen" and self.binding["native_screen"]:
            fit = self.adapter.fit_screen
        predict = fit(_plain(x), _plain(y), **options)
        return lambda b: validate(predict(_plain(b)), len(b), options["kind"])

    def fit(self, x: pd.DataFrame, y: pd.Series, **options: Any) -> Callable:
        """Fit an ordinary view with the chosen adapter."""
        return self._point("fit", x, y, **options)

    def fit_screen(self, x: pd.DataFrame, y: pd.Series, **options: Any) -> Callable:
        """Delegate a cheaper screen only to this adapter."""
        return self._point("fit_screen", x, y, **options)

    def fit_objective(self, x: pd.DataFrame, y: Any, **options: Any) -> Any:
        """Route native losses and binary reductions to this adapter."""
        self._record("objective", x, options["objective"], options["seed"])
        model = learners.fit_objective(self.adapter, _plain(x), _plain(y), **options)
        return _Estimator(model, options["objective"])


@dataclass(frozen=True)
class Profile:
    """A fit configuration, with all training delegated to the bound learner."""

    learner: learners.Learner
    options: dict

    @property
    def name(self) -> str:
        """Keep the identity of the underlying learner in every receipt."""
        return self.learner.name

    def fit(
        self,
        x: pd.DataFrame,
        y: pd.Series,
        *,
        kind: str,
        categorical: list[int],
        seed: int,
    ) -> Callable[[pd.DataFrame], np.ndarray]:
        """Use the learner's native point fit unless it accepts tree controls."""
        if not getattr(self.learner, "accepts_tree_options", False):
            return self.learner.fit(x, y, kind=kind, categorical=categorical, seed=seed)
        model = learners.fit_objective(
            self.learner,
            x,
            y,
            objective=kind,
            categorical=categorical,
            seed=seed,
            options=self.options,
        )
        if kind == "classification":
            return lambda b: model.predict_proba(b)[:, 1]
        return model.predict


def regularized(learner: learners.Learner) -> Profile:
    """Apply a smaller tree profile to the same backend when supported."""
    return Profile(
        learner,
        dict(
            iterations=460,
            learning_rate=0.065,
            depth=5,
            l2_leaf_reg=12,
            border_count=128,
            random_strength=0.6,
        ),
    )


def validate(values: Any, size: int, kind: str) -> np.ndarray:
    """Reject malformed predictions at the adapter boundary."""
    pred = np.asarray(values, dtype=float)
    if pred.shape != (size,) or not np.isfinite(pred).all():
        raise ValueError("Expected one finite prediction per request")
    if kind == "classification" and ((pred < 0) | (pred > 1)).any():
        raise ValueError("Expected positive-class probabilities")
    return pred


def cells(
    learner: learners.Learner,
    x: pd.DataFrame,
    labels: np.ndarray,
    *,
    categorical: list[int],
    seed: int,
) -> Callable[[pd.DataFrame], np.ndarray]:
    """Fit contiguous empirical cells natively or as binary cumulative events."""
    count = len(np.unique(labels))
    if learners.supports(learner, "multiclass_classification"):
        estimator = learners.fit_objective(
            learner,
            x,
            labels,
            objective="multiclass_classification",
            categorical=categorical,
            seed=seed,
            options=dict(iterations=300, depth=6, learning_rate=0.05, l2_leaf_reg=10),
        )
        order = np.asarray(estimator.classes_)
        if not np.array_equal(np.sort(order), np.arange(count)):
            raise ValueError("Unexpected histogram classes")

        def probability(batch: pd.DataFrame) -> np.ndarray:
            p = np.asarray(estimator.predict_proba(batch), dtype=float)
            if (
                p.shape != (len(batch), count)
                or not np.isfinite(p).all()
                or (p < 0).any()
                or not np.allclose(p.sum(axis=1), 1)
            ):
                raise ValueError("Invalid cell probabilities")
            return p[:, np.argsort(order)] / p.sum(axis=1, keepdims=True)

        return probability

    fits = [
        learner.fit(
            x,
            pd.Series((labels <= j).astype(int)),
            kind="classification",
            categorical=categorical,
            seed=seed,
        )
        for j in range(count - 1)
    ]

    def distribution(batch: pd.DataFrame) -> np.ndarray:
        p = np.column_stack(
            [validate(f(batch), len(batch), "classification") for f in fits]
        )
        cdf = np.maximum.accumulate(p, axis=1)
        return np.diff(cdf, axis=1, prepend=0.0, append=1.0)

    return distribution
