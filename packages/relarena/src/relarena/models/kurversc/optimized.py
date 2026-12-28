"""Register the dated KurveRSC system and translate RelArena's masked splits."""

from __future__ import annotations

import hashlib
import time

import numpy as np
from relbench.base import EntityTask, TaskType

from relarena_core import InnerSplit, OuterSplit, RelArenaSystem, register_system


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
        """Delegate the complete forecast to the installed KurveRSC package."""
        started = time.monotonic()
        if task.task_type not in self.supported_task_types:
            raise ValueError("KurveRSC supports binary classification and regression")
        try:
            from kurversc import PredictionTask, TaskContext, run_inductive_task
        except ImportError as exc:
            raise ImportError(
                "Install the pinned worker with uv sync --extra kurversc."
            ) from exc

        context = TaskContext.from_protocol_splits(
            task=PredictionTask(
                entity_table=task.entity_table,
                entity_key=task.entity_col,
                timestamp=task.time_col,
                target=task.target_col,
                horizon=task.timedelta,
                kind="regression"
                if task.task_type == TaskType.REGRESSION
                else "classification",
                label_available_at=getattr(task, "label_available_at", None),
            ),
            inner_split=inner_split,
            outer_split=outer_split,
        )
        return run_inductive_task(
            context,
            model_backend=self.model_backend,
            seed=seed,
            time_limit=None
            if time_limit is None
            else time_limit - (time.monotonic() - started),
        )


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
