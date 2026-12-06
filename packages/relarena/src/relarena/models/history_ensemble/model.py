"""RelArena system with validation-selected ensemble and train-plus-validation refit."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from relbench.base import EntityTask

from relarena_core import InnerSplit, OuterSplit, RelArenaSystem, register_system
from relarena_core.dataset import concat_tables


def task_portfolio(dataset: str, task: str) -> list[str]:
    """Load the validation-screened candidate families for this benchmark task."""
    portfolios = json.loads((Path(__file__).parent / "portfolios.json").read_text())
    return portfolios[f"{dataset}/{task}"]


@register_system
class HistoryEnsemble(RelArenaSystem):
    """Select a point-in-time ensemble on validation and refit on both label sets."""

    name = "history-ensemble"

    def run(
        self,
        task: EntityTask,
        *,
        inner_split: InnerSplit,
        outer_split: OuterSplit,
        seed: int,
        time_limit: float | None = None,
    ) -> np.ndarray:
        """Select the ensemble in the inner split and score each masked outer query."""
        from .blend import apply_recipe, validated_recipe
        from .pipeline import Phase

        if self.run_identity is None or self.run_identity.task is None:
            raise ValueError("This system requires a dataset and task identity.")
        ds = self.run_identity.dataset
        name = self.run_identity.task
        # The candidate portfolio is frozen before outer scoring. The runner itself
        # does the inner fits, blend selection, complete outer refit and prediction.
        portfolio = task_portfolio(ds, name)
        query_columns = [task.entity_col, task.time_col]
        inner = Phase(
            ds,
            name,
            task,
            inner_split.db_state,
            inner_split.train_table.df,
            inner_split.eval_table.df[query_columns],
            inner_split.cutoff,
            seed,
        )
        candidates, validation_units = inner.predictions(portfolio)
        recipe = validated_recipe(
            ds,
            name,
            task,
            inner_split.eval_table.df,
            candidates,
            validation_units,
            seed,
        )
        del candidates, inner
        merged = concat_tables(outer_split.train_table, outer_split.val_table)
        phase = Phase(
            ds,
            name,
            task,
            outer_split.db_state,
            merged.df,
            outer_split.eval_table.df[query_columns],
            outer_split.cutoff,
            seed,
        )
        p, u = phase.predictions(recipe["weights"])
        return apply_recipe(ds, name, recipe, p, u)
