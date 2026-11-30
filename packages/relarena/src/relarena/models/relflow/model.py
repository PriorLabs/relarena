"""Fixed shared relflow recipes, resolved only from original training-set size.

The harness owns both temporal splits and final scoring. This adapter performs
no HPO and never reloads benchmark data or reads hidden test labels.
"""

from __future__ import annotations

import copy
import json
import os
from functools import partial
from pathlib import Path
from typing import Any

import numpy as np
from relbench.base import Database, EntityTask, Table

from relarena_core.model import RelArenaModel
from relarena_core.registry import register_model, registry
from relarena_core.search_space import SearchSpace, TaskStats


def search_space(stats: TaskStats, *, schema_version: int = 1) -> SearchSpace:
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
    if schema_version != 1:
        config["schema_version"] = schema_version
    if schema_version == 6:
        config["recipe"].update(ordinal_hurdle=True, number_hurdle=True)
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


v4_search_space = partial(search_space, schema_version=4)
v5_search_space = partial(search_space, schema_version=5)


def v6_search_space(stats: TaskStats) -> SearchSpace:
    """Load the SMALL preset named by RELARENA_SMALL_PRESET; reject other sizes."""
    rows = stats.num_train_nodes
    if not 0 < rows < 20_000:
        raise ValueError("This preset package covers SMALL training sizes only")
    preset = json.loads(Path(os.environ["RELARENA_SMALL_PRESET"]).read_bytes())
    return SearchSpace(default_overrides={**preset, "training_rows": rows})


def v7_search_space(stats: TaskStats) -> SearchSpace:
    """Resolve the schema V7 preset for the training set's size tier.

    SMALL takes the frozen preset named by RELARENA_SMALL_PRESET; MEDIUM and LARGE
    take the packaged tiers.json preset, or the file named by RELARENA_MEDIUM_PRESET
    or RELARENA_LARGE_PRESET.
    """
    rows = stats.num_train_nodes
    if rows <= 0:
        raise ValueError(f"relflow needs a positive training size, got {rows!r}")
    tier = "small" if rows < 20_000 else "medium" if rows < 500_000 else "large"
    if tier == "small":
        return SearchSpace(
            default_overrides={
                **v6_search_space(stats).default_overrides,
                "schema_version": 7,
            }
        )
    override = os.environ.get(f"RELARENA_{tier.upper()}_PRESET")
    preset = (
        json.loads(Path(override).read_bytes())
        if override
        else json.loads(Path(__file__).with_name("tiers.json").read_text())[tier]
    )
    return SearchSpace(
        default_overrides={**preset, "training_rows": rows, "schema_version": 7}
    )


@register_model(search_space=v4_search_space)
class RelFlowV4Model(RelFlowModel):
    """V4 outcome histories, relational summaries and automatic hurdle regression."""

    name = "relflow-v4"
    schema_version = 4

    def __init__(self, config: dict[str, Any], **kwargs: Any) -> None:
        """Bind direct and registry callers to the named schema version."""
        super().__init__({**config, "schema_version": self.schema_version}, **kwargs)


@register_model(search_space=v5_search_space)
class RelFlowV5Model(RelFlowV4Model):
    """Point-in-time relational features with native nullable regression targets."""

    name = "relflow-v5"
    schema_version = 5


@register_model(search_space=v6_search_space)
class RelFlowV6Model(RelFlowV5Model):
    """Add the arithmetic mean of each entity's mature, supplied outcomes."""

    name = "relflow-v6"
    schema_version = 6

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
        """Apply the shared thread and kernel settings, then fit as V5 does."""
        from .device import configure

        configure(seed)
        super().fit(task, db, train_table, val_table, seed=seed, time_limit=time_limit)


@register_model(search_space=v7_search_space)
class RelFlowV7Model(RelFlowV6Model):
    """Position dated relation rows and prior outcomes by their own clocks."""

    name = "relflow-v7"
    schema_version = 7


def search_space_2026_11_30(stats: TaskStats) -> SearchSpace:
    """Return one frozen default per size tier, all packaged with the adapter.

    SMALL comes from presets/small-2026-11-30.json, MEDIUM and LARGE from tiers.json.
    Tiers follow num_train_nodes only (small < 20k <= medium < 500k).
    """
    rows = stats.num_train_nodes
    if rows <= 0:
        raise ValueError(f"relflow needs a positive training size, got {rows!r}")
    tier = "small" if rows < 20_000 else "medium" if rows < 500_000 else "large"
    here = Path(__file__).parent
    preset = (
        json.loads((here / "presets" / "small-2026-11-30.json").read_text())
        if tier == "small"
        else json.loads((here / "tiers.json").read_text())[tier]
    )
    return SearchSpace(
        default_overrides={**preset, "training_rows": rows, "schema_version": 7}
    )


@register_model(search_space=search_space_2026_11_30)
class RelFlow20261130Model(RelFlowV7Model):
    """relflow 0.6.0, schema v7, with frozen per-tier presets packaged in the adapter.

    SMALL stops each binary task by the label-free entropy rule (snapshot averaging
    over passes 1..k, with k the first pass whose mean prediction entropy falls to 0.84
    of the first pass's) and trains regression tasks to a fixed pass. MEDIUM and LARGE
    stop on a training holdout, with a wall-clock budget per fit (LARGE: 14 h, 35% to
    the tuning trial) that keeps every task inside RelArena's runtime policy. Runs are
    seeded but not bit-reproducible: fused attention kernels and TF32 trade exact
    reruns for speed and memory, and wall-clock budgets stop at hardware-dependent
    steps.
    """

    name = "relflow-2026-11-30"


registry.register_alias("relflow-latest", RelFlow20261130Model.name)
