"""Fixed shared relflow recipes, resolved only from original training-set size.

The harness owns both temporal splits and final scoring. This adapter performs
no HPO and never reloads benchmark data or reads hidden test labels.
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
from typing import Any

import numpy as np
from relbench.base import Database, EntityTask, Table

from relarena_core.model import RelArenaModel
from relarena_core.registry import register_model, registry
from relarena_core.search_space import SearchSpace, TaskStats


def search_space(stats: TaskStats) -> SearchSpace:
    """Return one frozen default, carrying its original tier through the refit."""
    tier = (
        "small"
        if stats.num_train_nodes < 20_000
        else "medium"
        if stats.num_train_nodes < 500_000
        else "large"
    )
    recipes = json.loads(Path(__file__).with_name("recipes.json").read_text())
    config = copy.deepcopy(recipes[tier])
    config["training_rows"] = stats.num_train_nodes
    return SearchSpace(default_overrides=config)


@register_model(search_space=search_space)
class RelFlowModel(RelArenaModel):
    """Fit the fixed size-tier recipe, using only supplied censored data."""

    name = "relflow-2026-11-04"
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
        """Derive label-free structure and fit eight full passes at constant LR."""
        from .training import fit

        self.fitted = fit(
            task,
            db,
            train_table,
            self.config,
            seed=seed,
            time_limit=time_limit,
            phase=None if self.run_identity is None else self.run_identity.phase,
            namespace="database"
            if self.run_identity is None
            else self.run_identity.dataset,
        )

    def predict(self, task: EntityTask, db: Database, table: Table) -> np.ndarray:
        """Return one finite scalar or positive-class probability per input row."""
        from .training import predict

        if not hasattr(self, "fitted"):
            raise RuntimeError("Fit the relflow model before predicting.")
        return predict(self.fitted, task, db, table)


def search_space_2026_11_30(stats: TaskStats) -> SearchSpace:
    """Return one frozen default per size tier from recipes-2026-11-30.json.

    Tiers follow num_train_nodes only (small < 20k <= medium < 500k <= large).
    """
    rows = stats.num_train_nodes
    if rows <= 0:
        raise ValueError(f"relflow needs a positive training size, got {rows!r}")
    tier = "small" if rows < 20_000 else "medium" if rows < 500_000 else "large"
    recipes = json.loads(
        Path(__file__).with_name("recipes-2026-11-30.json").read_text()
    )
    return SearchSpace(
        default_overrides={**recipes[tier], "training_rows": rows, "schema_version": 7}
    )


@register_model(search_space=search_space_2026_11_30)
class RelFlow20261130Model(RelFlowModel):
    """relflow 0.6.0 with schema V7: outcome histories and dated related rows.

    SMALL stops every task by one label-free entropy rule (snapshot averaging over
    passes 1..k, with k the first pass whose mean prediction entropy falls to 0.8 of
    the first pass's); regression predicts a distribution over quantile bins so the
    same rule applies, and reads out its median. MEDIUM and LARGE
    stop on a training holdout, with a wall-clock budget per fit (LARGE: 14 h, 35% to
    the tuning trial) that keeps every task inside RelArena's runtime policy. Runs are
    seeded but not bit-reproducible: fused attention kernels and TF32 trade exact
    reruns for speed and memory, and wall-clock budgets stop at hardware-dependent
    steps.
    """

    name = "relflow-2026-11-30"

    def __init__(self, config: dict[str, Any], **kwargs: Any) -> None:
        """Bind direct and registry callers to schema V7."""
        super().__init__({**config, "schema_version": 7}, **kwargs)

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
        """Apply the fixed thread and kernel settings, then fit."""
        from .device import configure

        configure()
        super().fit(task, db, train_table, val_table, seed=seed, time_limit=time_limit)


registry.register_alias("relflow-latest", RelFlow20261130Model.name)
