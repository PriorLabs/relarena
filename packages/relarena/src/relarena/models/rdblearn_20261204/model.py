"""Register the RDBLearn hopkeeper submission with the RelArena harness.

Fit and predict go to ``RelBenchV1Estimator`` on the RDBLearn ``hopkeeper``
branch (https://github.com/HKUSHXLab/rdblearn). That estimator uses HopKeeper,
``raw_dtypes=True``, and temporal-diff turned off for those columns. Hop
selection and the final train+val refit stay with the harness. HopKeeper
matrices are stored with this model's ``CacheConfig``.
"""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
from relarena_core.model import RelArenaModel
from relarena_core.predict_contract import predict_to_contract
from relarena_core.registry import register_model
from relarena_core.search_space import SearchSpace
from relbench.base import Database, EntityTask, Table, TaskType

from .features import HOPS, cached_matrix, matrix_key

_SOURCE = "collector"
_FIT_MODES = ("fit_preprocessors", "fit_with_cache")


def prediction_settings(config: dict[str, Any]) -> tuple[str, int | None]:
    """Return the TabPFN fit mode and the optional predict batch size.

    The submission default is ``fit_preprocessors`` and one predict call.
    ``RDBLEARN_FIT_MODE`` and ``RDBLEARN_PREDICT_BATCH_SIZE`` override ``config``
    for a local run. Batched prediction is that override.
    """
    fit_mode = os.environ.get(
        "RDBLEARN_FIT_MODE", config.get("fit_mode", "fit_preprocessors")
    )
    if fit_mode not in _FIT_MODES:
        raise ValueError(f"fit_mode must be one of {_FIT_MODES}, got {fit_mode!r}")
    if "RDBLEARN_PREDICT_BATCH_SIZE" in os.environ:
        raw = os.environ["RDBLEARN_PREDICT_BATCH_SIZE"].strip()
        batch: int | None = None if raw.lower() in {"", "none"} else int(raw)
    else:
        configured = config.get("predict_batch_size")
        batch = None if configured is None else int(configured)
    if batch is not None and batch <= 0:
        batch = None
    return str(fit_mode), batch

#: ``feature_source`` is recorded on every trial and is not tuned.
RDBLEARN_HOPKEEPER_SPACE = SearchSpace(
    default_overrides={"max_depth": HOPS[0], "feature_source": _SOURCE},
    fixed_grid=[
        {"max_depth": depth, "feature_source": _SOURCE} for depth in HOPS
    ],
)


def load_rdblearn() -> SimpleNamespace:
    """Import the installed RDBLearn hopkeeper branch.

    Does not import ``rdblearn.relarena_model``. That module registers a
    different method name.
    """
    try:
        from rdblearn.relbench_v1 import (  # noqa: PLC0415
            DEFAULT_MODEL,
            DEFAULT_RECENCY_WINDOW,
            RelBenchV1Estimator,
            database_to_rdb,
            default_device,
            key_mappings_for_task,
            label_frame,
        )
    except ImportError as exc:
        raise ImportError(
            "rdblearn is not installed. Install the hopkeeper branch: "
            "rdblearn @ git+https://github.com/HKUSHXLab/rdblearn.git@hopkeeper"
        ) from exc
    return SimpleNamespace(
        DEFAULT_MODEL=DEFAULT_MODEL,
        DEFAULT_RECENCY_WINDOW=DEFAULT_RECENCY_WINDOW,
        RelBenchV1Estimator=RelBenchV1Estimator,
        database_to_rdb=database_to_rdb,
        default_device=default_device,
        key_mappings_for_task=key_mappings_for_task,
        label_frame=label_frame,
    )


def _task_type_name(task: EntityTask) -> str:
    if task.task_type == TaskType.BINARY_CLASSIFICATION:
        return "classification"
    if task.task_type == TaskType.REGRESSION:
        return "regression"
    raise ValueError(f"Unsupported task type: {task.task_type}")


def _resolve_task_id(identity: Any) -> str | None:
    if identity is None or not identity.dataset or not identity.task:
        return None
    return f"relbench::{identity.dataset}::{identity.task}"


@register_model(search_space=RDBLEARN_HOPKEEPER_SPACE)
class RDBLearnHopkeeperModel(RelArenaModel):
    """HopKeeper features from the RDBLearn hopkeeper branch.

    The harness chooses the hop.
    """

    name = "rdblearn-2026-12-04"
    supported_task_types = frozenset(
        {TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION}
    )
    refit_on_full_data = True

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
        """Fit one hop on the table the harness passed.

        ``val_table`` and ``time_limit`` are unused. On the final test fit the
        harness passes train+val and ``val_table=None``.
        """
        del val_table, time_limit
        api = load_rdblearn()
        depth = int(self.config.get("max_depth", 4))
        self._depth = depth
        self._history_table = train_table
        task_type = _task_type_name(task)
        task_id = _resolve_task_id(self.run_identity)
        train_df = api.label_frame(train_table.df, task.entity_col)
        fit_mode, predict_batch = prediction_settings(self.config)
        estimator_cls = api.RelBenchV1Estimator
        if predict_batch is not None:
            class _BatchedPredict(api.RelBenchV1Estimator):
                def _rdb_config(self):
                    return super()._rdb_config().model_copy(
                        update={"predict_batch_size": predict_batch}
                    )

            estimator_cls = _BatchedPredict
        self.estimator_ = estimator_cls(
            task_type,
            max_depth=depth,
            model=api.DEFAULT_MODEL,
            hub=False,
            period=False,
            task_id=task_id,
            text_encoder="tfidf",
            context_strategy="hard_pool",
            recency_window=api.DEFAULT_RECENCY_WINDOW,
            hurdle="auto",
            seed=seed,
            model_params={"device": api.default_device(), "fit_mode": fit_mode},
            feature_source=_SOURCE,
            raw_dtypes=True,
            cache_max_depth=4,
            feature_cache=self._feature_cache(task, db, train_table, train_table),
        )
        self.estimator_.fit(
            train_df,
            task.target_col,
            api.database_to_rdb(db, name="rdblearn-2026-12-04"),
            api.key_mappings_for_task(task, db),
            task.time_col,
            task_id=task_id,
            db=db,
            train_key=id(train_table),
            task=task,
        )
        self._task_type = task.task_type

    def predict(self, task: EntityTask, db: Database, table: Table) -> np.ndarray:
        """Predict one row per entity in ``table``.

        The estimator keeps the database from ``fit``. ``db`` is still used to
        name the cached eval matrix.
        """
        self.estimator_.feature_cache = self._feature_cache(
            task, db, table, self._history_table
        )
        api = load_rdblearn()
        frame = api.label_frame(table.df, task.entity_col)
        if task.target_col in frame.columns:
            frame = frame.drop(columns=[task.target_col])
        return predict_to_contract(self.estimator_, frame, task.task_type)

    def _feature_cache(
        self,
        task: EntityTask,
        db: Database,
        anchors: Table,
        history: Table,
    ) -> Any:
        key = matrix_key(task, db, anchors, history, self._depth, self.run_identity)

        def feature_cache(compute: Any) -> pd.DataFrame:
            return cached_matrix(self.cache, key, compute)

        return feature_cache
