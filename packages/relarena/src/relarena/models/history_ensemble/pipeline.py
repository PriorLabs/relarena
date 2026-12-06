"""Build phase-censored feature families and score independent queries."""

from __future__ import annotations

import gc
from collections import defaultdict
from collections.abc import Iterable

import numpy as np
import pandas as pd
from relbench.base import Database, EntityTask

from .estimators import predict_candidate, scales
from .features import make_features, train_frame, training_rows
from .history import integers, seconds, take

PARENT = {
    "social": "v1",
    "socialaug": "v2",
    "retail": "v1",
    "forum": "v1",
    "clinical": "v1",
    "combined": "clinical",
    "programstudy": "combined",
    "market": "v2",
    "survival": "forum",
    "merch": "retail",
}


def as_frame(d: dict[str, np.ndarray]) -> pd.DataFrame:
    """Construct a numeric feature frame and replace nonfinite values."""
    return pd.DataFrame(
        {k: np.asarray(v, dtype="float32") for k, v in d.items()}
    ).replace([np.inf, -np.inf], np.nan)


class Phase:
    """Cache fitted feature families within one temporal evaluation phase."""

    def __init__(
        self,
        ds: str,
        name: str,
        task: EntityTask,
        db: Database,
        train: pd.DataFrame,
        query: pd.DataFrame,
        cutoff: pd.Timestamp,
        seed: int,
    ) -> None:
        """Bind the phase database, eligible labels and requested forecast anchors."""
        self.ds, self.name, self.task, self.db, self.cutoff, self.seed = (
            ds,
            name,
            task,
            db,
            cutoff,
            seed,
        )
        self.train = train.sort_values(
            [task.time_col, task.entity_col], kind="stable"
        ).reset_index(drop=True)
        self.query = query[[task.entity_col, task.time_col]].reset_index(drop=True)
        self.tables = {k: v.df for k, v in db.table_dict.items()}
        self.pairs = {}
        self.rowsets = {}

    def rows(self, advanced: bool) -> pd.DataFrame:
        """Return the deterministic fitting rows for a historical feature family."""
        if advanced not in self.rowsets:
            if advanced:
                from .augmented import commerce_windows

                source = commerce_windows(
                    self.ds, self.task, self.tables, self.train, self.cutoff
                )
            else:
                source = self.train
            self.rowsets[advanced] = training_rows(
                self.task, source, self.seed, 480000 if advanced else 460000
            )
        return self.rowsets[advanced]

    def extension(self, version: str, rows: pd.DataFrame) -> pd.DataFrame:
        """Build additional domain-specific features for a fitted family."""
        t = self.task
        ids = integers(rows[t.entity_col])
        ends = np.minimum(
            seconds(rows[t.time_col]), pd.Timestamp(self.cutoff).value // 10**9
        )
        d = {}
        if version == "retail":
            from .retail import retail_extra

            retail_extra(self.ds, t, self.tables, self.train, ids, ends, d)
        elif version in ("social", "socialaug"):
            from .event_communities import extra_event

            extra_event(self.tables, t, self.train, ids, ends, d)
        elif version == "forum":
            from .forum_extra import forum_extra

            forum_extra(self.tables, t, self.train, ids, ends, d)
        elif version == "clinical":
            from .clinical import graph_features, site_scores

            return (
                site_scores(self.tables, ids, ends, self.seed)
                if self.name == "site-success"
                else graph_features(self.tables, ids, ends)
            )
        elif version == "market":
            from .avito_peers import marketplace

            marketplace(self.tables, t, ids, ends, d)
        elif version == "merch":
            from .merchandise import merchandise

            merchandise(self.ds, self.tables, t, self.train, ids, ends, d)
        elif version == "survival":
            from .survival import survival

            survival(self.tables, t, self.train, ids, ends, d)
        elif version == "programstudy":
            from .study_neighbors import study_graph_extras

            return study_graph_extras(self.tables, ids, ends)
        else:
            raise KeyError(version)
        return as_frame(d)

    def pair(self, version: str) -> tuple[pd.DataFrame, np.ndarray, pd.DataFrame]:
        """Assemble training and query matrices aligned to the training schema."""
        if version in self.pairs:
            return self.pairs[version]
        if version in ("v1", "v2"):
            if version == "v2":
                from .advanced_features import advanced_frame, advanced_train

                fit, query = advanced_train, advanced_frame
            else:
                fit, query = train_frame, make_features
            a, y = fit(self.ds, self.task, self.db, self.train, self.cutoff, self.seed)
            b = query(self.ds, self.task, self.db, self.train, self.query, self.cutoff)
        else:
            a, y, b = self.pair(PARENT[version])
            rows = self.rows(version in ("socialaug", "market", "eventcast"))
            if version in ("text", "combined"):
                from .study_text import text_pair

                key = self.task.entity_col
                x, z = text_pair(
                    self.tables,
                    self.task,
                    integers(rows[key]),
                    rows[self.task.time_col],
                    y,
                    integers(self.query[key]),
                    self.seed,
                )
            else:
                x = self.extension(version, rows)
                z = self.extension(version, self.query)
            a = pd.concat([a, x], axis=1)
            b = pd.concat([b, z], axis=1)
        if not a.columns.is_unique or not b.columns.is_unique:
            raise ValueError(f"Duplicate feature in {version}")
        b = b.reindex(columns=a.columns)
        self.pairs[version] = (a, y, b)
        return self.pairs[version]

    def predictions(
        self, keys: Iterable[str]
    ) -> tuple[dict[str, np.ndarray], np.ndarray]:
        """Return each named component's pointwise predictions and monetary units."""
        outputs = {}
        units = np.ones(len(self.query))
        group = defaultdict(list)
        for k in keys:
            v, m = k.split("/", 1)
            group[v].append(m)
        for version, methods in group.items():
            if version == "program":
                from .site_model import site_candidates

                site = site_candidates(
                    self.tables, self.task, self.train, self.cutoff, self.seed
                )
                ids = integers(self.query[self.task.entity_col])
                for method in methods:
                    outputs[version + "/" + method] = take(site[method], ids, 0.4)
                continue
            a, y, b = self.pair(version)
            if self.name in ("item-sales", "item-ltv"):
                units = scales(self.ds, self.name, b)
            for method in methods:
                p = predict_candidate(
                    self.ds, self.name, self.task, a, y, b, method, self.seed
                )
                p = np.asarray(p, dtype=float)
                if p.shape != (len(b),) or not np.isfinite(p).all():
                    raise ValueError(f"Invalid prediction in {version}/{method}")
                outputs[version + "/" + method] = p
            gc.collect()
        return outputs, units
