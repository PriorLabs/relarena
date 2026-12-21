"""Run KurveRSC 0.3.0 on masked RelArena splits in its own Python environment.

The existing KurveRSC extra exports the version-2 protocol. The worker uses
a different pandas and GraphReduce stack, installed as documented in
docs/models/kurversc-optimized.md. RelArena alone scores the returned vector.
"""

from __future__ import annotations

import copy
import os
import shutil
import subprocess
import tempfile
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
from relbench.base import Database, EntityTask, Table, TaskType

from relarena_core import InnerSplit, OuterSplit, RelArenaSystem, register_system


def _clocked(table: Table, *, source: bool = False) -> Table:
    """Declare strict event time on a shallow copy of the RelBench wrapper."""
    if getattr(table, "cutoff_boundary", None) not in (None, "strict"):
        raise ValueError("KurveRSC requires strict event cutoffs")
    view = copy.copy(table)
    view.cutoff_boundary = "strict"
    if source:
        if getattr(table, "available_col", None) not in (None, table.time_col):
            raise ValueError("KurveRSC requires availability at event time")
        view.available_col = table.time_col
    return view


def _database(db: Database) -> Database:
    """Keep the caller's censored frames, keys and table order."""
    return Database({k: _clocked(v, source=True) for k, v in db.table_dict.items()})


def _aligned_predictions(
    task: EntityTask, requests: pd.DataFrame, output: Path
) -> np.ndarray:
    """Match every masked request exactly once, preserving the caller's order."""
    keys = [task.entity_col, task.time_col]
    frame = pd.read_parquet(output / "predictions.parquet")
    expected = pd.MultiIndex.from_frame(requests[keys])
    actual = pd.MultiIndex.from_frame(frame[keys])
    if not expected.is_unique or not actual.is_unique or len(actual) != len(expected):
        raise ValueError("Expected one KurveRSC prediction per unique request")
    positions = actual.get_indexer(expected)
    if (positions < 0).any():
        raise ValueError("KurveRSC prediction keys differ from the masked requests")
    values = frame["prediction"].to_numpy(dtype=float)[positions]
    if not np.isfinite(values).all():
        raise ValueError("Non-finite KurveRSC predictions")
    if (
        task.task_type == TaskType.BINARY_CLASSIFICATION
        and ((values < 0) | (values > 1)).any()
    ):
        raise ValueError("KurveRSC probabilities must be in [0, 1]")
    return values


@register_system
class KurveRSC20261221System(RelArenaSystem):
    """Search shared GraphReduce features and refit with CatBoost on CPU."""

    name = "kurversc-2026-12-21"
    supported_task_types = frozenset(
        {TaskType.BINARY_CLASSIFICATION, TaskType.REGRESSION}
    )

    def run(
        self,
        task: EntityTask,
        *,
        inner_split: InnerSplit,
        outer_split: OuterSplit,
        seed: int,
        time_limit: float | None = None,
    ) -> np.ndarray:
        """Export censored splits and run one isolated, bounded forecast."""
        if seed != 0:
            raise ValueError("KurveRSC 0.3.0 uses deployment seed 0")
        if task.task_type not in self.supported_task_types:
            raise ValueError("KurveRSC supports binary classification and regression")
        budget = 23 * 3600
        deadline = time.monotonic() + (
            budget if time_limit is None else min(budget, time_limit)
        )

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise TimeoutError("KurveRSC time budget exhausted")
            return seconds

        remaining()
        worker = shutil.which(
            os.environ.get("KURVERSC_OPTIMIZED", "kurversc-optimized")
        )
        if not worker:
            raise FileNotFoundError(
                "Set KURVERSC_OPTIMIZED to the installed kurversc-optimized "
                "executable. See docs/models/kurversc-optimized.md."
            )
        try:
            from kurversc.task_context import PredictionTask, TaskContext
        except ImportError as exc:
            raise ImportError("Install relarena[kurversc] for split export") from exc

        identity = self.run_identity
        definition = PredictionTask(
            entity_table=task.entity_table,
            entity_key=task.entity_col,
            timestamp=task.time_col,
            target=task.target_col,
            horizon=task.timedelta,
            kind="regression"
            if task.task_type == TaskType.REGRESSION
            else "classification",
            label_available_at=getattr(task, "label_available_at", None),
            name=identity.task if identity and identity.task else "prediction",
        )
        context = TaskContext.from_protocol_splits(
            task=definition,
            inner_split=replace(
                inner_split,
                db_state=_database(inner_split.db_state),
                train_table=_clocked(inner_split.train_table),
                eval_table=_clocked(inner_split.eval_table),
            ),
            outer_split=replace(
                outer_split,
                db_state=_database(outer_split.db_state),
                train_table=_clocked(outer_split.train_table),
                val_table=_clocked(outer_split.val_table),
                eval_table=_clocked(outer_split.eval_table),
            ),
            dataset_name=identity.dataset if identity else "database",
        )
        with tempfile.TemporaryDirectory(prefix="kurversc-") as scratch:
            manifest = context.export(Path(scratch) / "input")
            output = Path(scratch) / "output"
            command = [
                worker,
                "--context",
                str(manifest),
                "--output",
                str(output),
                "--seed",
                str(seed),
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
            # Keep the harness's Python packages and thread pools out of the worker.
            env = {k: v for k, v in os.environ.items() if not k.startswith("KURVERSC_")}
            env.pop("PYTHONPATH", None)
            env.update(
                OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1",
                VECLIB_MAXIMUM_THREADS="1",
                MKL_NUM_THREADS="1",
            )
            try:
                subprocess.run(command, check=True, timeout=remaining(), env=env)
            except subprocess.TimeoutExpired as exc:
                raise TimeoutError("KurveRSC time budget exhausted") from exc
            values = _aligned_predictions(task, outer_split.eval_table.df, output)
        remaining()
        return values
