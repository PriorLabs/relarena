"""Run KurveRSC 0.3.0 on masked splits with one installation.

The same package exports the version-2 protocol and runs the forecast in
a subprocess under the current interpreter. RelArena alone scores the result.
"""

from __future__ import annotations

import copy
import hashlib
import os
import shutil
import subprocess
import sys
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


def _aliases(db: Database, entity: str) -> dict[str, str]:
    """Freeze traversal order on the inner database before bounded path search."""

    def signature(name: str) -> tuple:
        table = db.table_dict[name]
        columns = tuple(
            (
                col == table.pkey_col,
                col == table.time_col,
                col in table.fkey_col_to_pkey_table,
                str(dtype),
            )
            for col, dtype in table.df.dtypes.items()
        )
        return name != entity, columns, len(table.df)

    # Read values only for tables indistinguishable by roles, types and size.
    groups: dict[tuple, list[str]] = {}
    for name in db.table_dict:
        groups.setdefault(signature(name), []).append(name)

    def fingerprint(name: str) -> bytes:
        frame = db.table_dict[name].df
        digest = hashlib.sha256()
        for start in range(0, len(frame), 65536):
            rows = pd.util.hash_pandas_object(
                frame.iloc[start : start + 65536], index=False
            )
            digest.update(rows.to_numpy().tobytes())
        return digest.digest()

    ordered = []
    for _, group in sorted(groups.items()):
        if len(group) > 1:
            group.sort(key=lambda name: (fingerprint(name), name))
        ordered.extend(group)
    return {name: f"table_{index:04d}" for index, name in enumerate(ordered)}


def _fields(
    db: Database, aliases: dict[str, str], cutoff: pd.Timestamp, protected: set
) -> dict:
    """Replace field spelling in every bounded search by a frozen training rank."""
    mappings = {}
    for name, table in db.table_dict.items():
        df = table.df
        if table.time_col:
            mask = df[table.time_col].lt(cutoff)
            if not mask.all():
                df = df.loc[mask]
        # Use a bounded profile even for very wide source tables. The same
        # fields receive their inner aliases throughout the outer refit.
        sample = df.iloc[:4096]
        groups = {}
        ignore = {table.pkey_col, table.time_col, "index", "__index_level_0__"}
        for key in df:
            if key in ignore or (
                key in protected and key not in table.fkey_col_to_pkey_table
            ):
                continue
            values = sample[key]
            parent = table.fkey_col_to_pkey_table.get(key)
            try:
                distinct = values.nunique()
            except TypeError:
                values = values.astype(str)
                distinct = values.nunique()
            signature = (
                aliases.get(parent, ""),
                -int(distinct > 1),
                -int(values.count()),
                -int(distinct),
                str(df[key].dtype),
                pd.util.hash_pandas_object(values, index=False).to_numpy().tobytes(),
            )
            groups.setdefault(signature, []).append(key)
        ordered = []
        for _, group in sorted(groups.items()):
            if len(group) > 1:
                # Do not resolve non-identical profile ties by alphabet.
                def fingerprint(key: str, source: pd.DataFrame = df) -> bytes:
                    digest = hashlib.sha256()
                    for start in range(0, len(source), 65536):
                        values = source[key].iloc[start : start + 65536]
                        digest.update(
                            pd.util.hash_pandas_object(values, index=False)
                            .to_numpy()
                            .tobytes()
                        )
                    return digest.digest()

                group.sort(key=fingerprint)
            ordered.extend(group)
        mappings[name] = {k: f"field_{i:04d}" for i, k in enumerate(ordered)}
    return mappings


def _database(
    db: Database, aliases: dict[str, str], fields: dict | None = None
) -> Database:
    """Reuse the inner layout without copying or mutating the source frames."""
    if db.table_dict.keys() != aliases.keys():
        raise ValueError("Inconsistent source tables between splits")
    tables = {}
    for name, alias in aliases.items():
        view = _clocked(db.table_dict[name], source=True)
        keys = view.fkey_col_to_pkey_table
        mapping = {} if fields is None else fields[name]
        view.df = view.df.rename(columns=mapping, copy=False)
        if not view.df.columns.is_unique:
            raise ValueError("Field alias collision")
        view.fkey_col_to_pkey_table = dict(
            sorted(
                (mapping.get(col, col), aliases[parent]) for col, parent in keys.items()
            )
        )
        tables[alias] = view
    return Database(tables)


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
class KurveRSC20261226System(RelArenaSystem):
    """Search and refit with one fixed learner throughout a benchmark run."""

    model_backend = "catboost"

    name = "kurversc-2026-12-26"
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
        try:
            from kurversc import fast_graph
            from kurversc.task_context import PredictionTask, TaskContext

            if not hasattr(fast_graph, "SharedGraph"):
                raise ImportError("Missing graph backend")
        except ImportError as exc:
            raise ImportError(
                "Install the pinned worker with uv sync --extra kurversc."
            ) from exc

        aliases = _aliases(inner_split.db_state, task.entity_table)

        fields = _fields(
            inner_split.db_state,
            aliases,
            inner_split.cutoff,
            {task.target_col, task.time_col, getattr(task, "label_available_at", None)},
        )

        def labels(table: Table) -> Table:
            view = _clocked(table)
            # Some task tables use a placeholder for the entity reference.
            view.fkey_col_to_pkey_table = {task.entity_col: aliases[task.entity_table]}
            return view

        definition = PredictionTask(
            entity_table=aliases[task.entity_table],
            entity_key=task.entity_col,
            timestamp=task.time_col,
            target=task.target_col,
            horizon=task.timedelta,
            kind="regression"
            if task.task_type == TaskType.REGRESSION
            else "classification",
            label_available_at=getattr(task, "label_available_at", None),
            name="prediction",
        )
        context = TaskContext.from_protocol_splits(
            task=definition,
            inner_split=replace(
                inner_split,
                db_state=_database(inner_split.db_state, aliases, fields),
                train_table=labels(inner_split.train_table),
                eval_table=labels(inner_split.eval_table),
            ),
            outer_split=replace(
                outer_split,
                db_state=_database(outer_split.db_state, aliases, fields),
                train_table=labels(outer_split.train_table),
                val_table=labels(outer_split.val_table),
                eval_table=labels(outer_split.eval_table),
            ),
            dataset_name="database",
        )
        scratch_root = os.environ.get("KURVERSC_SCRATCH_DIR")
        audit_root = os.environ.get("KURVERSC_AUDIT_DIR")
        with tempfile.TemporaryDirectory(
            prefix="kurversc-", dir=scratch_root
        ) as scratch:
            manifest = context.export(Path(scratch) / "input")
            output = Path(scratch) / "output"
            command = [
                sys.executable,
                "-m",
                "relarena.models.kurversc.inductive",
                "--context",
                str(manifest),
                "--output",
                str(output),
                "--model-backend",
                self.model_backend,
                "--threads",
                "4",
                "--memory",
                "20GiB",
            ]
            # Limit nested thread pools and ignore inherited search overrides.
            env = {k: v for k, v in os.environ.items() if not k.startswith("KURVERSC_")}
            env.pop("PYTHONPATH", None)
            env.update(
                TMPDIR=str(Path(scratch).resolve()),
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
            if audit_root:
                audit = Path(tempfile.mkdtemp(prefix="kurversc-", dir=audit_root))
                for filename in (
                    "selection.json",
                    "portable-results.json",
                    "predictions.parquet",
                ):
                    shutil.copyfile(output / filename, audit / filename)
        remaining()
        return values


def system_with_learner(model_backend: str) -> type[KurveRSC20261226System]:
    """Create an unregistered local system with an explicit worker-side learner.

    Pass a built-in KurveRSC name or an installed module:factory. The factory
    is invoked once, inside the worker, and takes a threads keyword argument.
    """
    if not isinstance(model_backend, str) or not model_backend.strip():
        raise ValueError("An explicit learner name or factory is required")
    tag = hashlib.sha256(model_backend.encode()).hexdigest()[:12]

    class ConfiguredSystem(KurveRSC20261226System):
        name = f"{KurveRSC20261226System.name}-local-{tag}"

    ConfiguredSystem.model_backend = model_backend
    return ConfiguredSystem
