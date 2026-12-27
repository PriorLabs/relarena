"""Build the competing forecasts only on the inner split and refit one recipe."""

from __future__ import annotations

import argparse
import gc
import json
from dataclasses import asdict
from pathlib import Path
from time import perf_counter
from typing import Any

import numpy as np
import pandas as pd
from graphreduce import request_rates
from graphreduce.request_graph import DAY, col
from graphreduce.request_propagation import Propagation, payload, value
from kurversc import (
    fast,
    learners,
    task_source,
    timed_history,
)
from kurversc import (
    recovery_context as rc,
)
from kurversc import (
    recovery_graph as rg,
)
from kurversc import (
    recovery_search as rs,
)

from . import backend, portfolio, vintage


class Neighborhoods(Propagation):
    """Use the same as-of memberships to summarize between-neighbor spread."""

    def _plan(self, g: rg.RecoveryGraph) -> None:
        """Allocate one dictionary to the widest eligible terminal at training."""
        super()._plan(g)
        if g.phase != "inner" or hasattr(self, "attribute_id"):
            return

        def fields(route: dict) -> list[str]:
            table = g.db[route["terminal"]]
            banned = {
                *g.excluded_fields,
                *table.parents,
                table.pk,
                table.clock,
                "index",
                "__index_level_0__",
            }
            return sorted(k for k in table.schema.names if k not in banned)

        def priority(route: dict) -> tuple:
            # Prefer more attributes, then fewer joins and broader historical coverage.
            return len(fields(route)), -len(route["path"]), len(route["histories"])

        self.attribute_id = None
        self.encoder = None
        self.attribute_fields = []
        if self._paths:
            best = max(self._paths, key=priority)
            self.attribute_fields = fields(best)
            if self.attribute_fields:
                self.attribute_id = best["id"]

    def describe(self) -> dict:
        """Persist only the training plan. No vocabulary or request rows."""
        description = super().describe()
        encoder = getattr(self, "encoder", None)
        audit = (
            {}
            if encoder is None
            else {k: v for k, v in encoder.audit.items() if k != "compact_levels"}
        )
        description["attributes"] = dict(
            route=getattr(self, "attribute_id", None), **audit
        )
        return description

    def _attributes(self, g: rg.RecoveryGraph, route: dict) -> pd.DataFrame | None:
        """Fit a historical dictionary, then aggregate per request."""
        import pyarrow as pa
        import pyarrow.parquet as pq
        from graphreduce import source_annotation
        from graphreduce.feature_schema import profile_feature_schema

        i = route["id"]
        prefix = f"prop{i}_attribute_"
        if i != self.attribute_id or not self._needs(prefix):
            return None

        table = g.db[route["terminal"]]
        pk = col(table.pk)
        if g.phase == "inner":
            start = "(SELECT min(cut) FROM q)"
            visible = (
                ""
                if table.clock
                else f"AND {pk} IN (SELECT obj FROM kr_m{i} WHERE cut={start})"
            )
            sample = g.sql(f"""SELECT {",".join(map(col, self.attribute_fields))}
                FROM {table.node} WHERE __kr_ready < {start} {visible}
                ORDER BY hash({pk}),{pk} LIMIT 12000""").fetchdf()
            fields = (
                list(profile_feature_schema(sample).feature_columns)
                if len(sample)
                else []
            )
            plan = source_annotation.payload_plan(
                sample[fields], structural=set(), original=set()
            )
            self.encoder = source_annotation.SourceAnnotation().fit(sample, plan=plan)

        encoder = self.encoder
        use = sorted({k for group in encoder.plan.values() for k in group})
        if not use:
            return None
        if not set(use).issubset(self.attribute_fields):
            raise ValueError("Attribute plan changed during refit")
        # Only the final object lookup is batched. No cross-request sampling,
        # feature scaling, vocabulary fit, or adaptive limit is applied here.
        sql = f"""SELECT d.{pk} AS __object_key,{",".join("d." + col(c) for c in use)}
            FROM {table.node} d SEMI JOIN (SELECT DISTINCT obj FROM kr_m{i}) m
            ON d.{pk}=m.obj"""
        path = Path(g.backing.name) / f"attribute-{i}.parquet"
        reader = g.sql(sql).fetch_record_batch(4096)
        # Materialize the schema even when this particular batch has no links.
        probe = pd.DataFrame({k: pd.Series([None], dtype=object) for k in use})
        attributes = list(encoder.transform(probe))
        if not attributes:
            reader.close()
            return None
        schema = pa.schema(
            [("obj", pa.int64()), *((k, pa.float32()) for k in attributes)]
        )
        with pq.ParquetWriter(path, schema) as writer:
            for block in reader:
                raw = block.to_pandas().set_index("__object_key")
                if not len(raw):
                    continue
                annotated = encoder.transform(raw)
                if not raw.index.equals(annotated.index):
                    raise ValueError("Misaligned neighbor annotation")
                annotated.insert(0, "obj", raw.index)
                writer.write_table(
                    pa.Table.from_pandas(annotated, schema=schema, preserve_index=False)
                )
        terms = []
        for field in attributes:
            for fn in ("avg", "sum", "max", "stddev_samp"):
                key = f"{prefix}{field}_{fn}"
                if self._needs(key):
                    terms.append(f"{fn}(a.{field}::DOUBLE) AS {key}")
                    self._lineage[key] = dict(route=i, reduction=fn, source=field)
        if not terms:
            return None
        g.con.from_parquet(str(path)).create_view("attribute_map", replace=True)
        try:
            return g.frame(f"""SELECT m.rid,{",".join(terms)}
                FROM (SELECT DISTINCT rid,cut,obj FROM kr_m{i}) m
                JOIN {table.node} d ON m.obj=d.{pk} AND d.__kr_ready<m.cut
                JOIN attribute_map a ON m.obj=a.obj GROUP BY m.rid""")
        finally:
            g.sql("DROP VIEW attribute_map")

    def _context(
        self,
        g: rg.RecoveryGraph,
        route: dict,
        scopes: list,
        cache: dict,
        change: tuple | None = None,
    ) -> pd.DataFrame:
        ordinary = super()._context(g, route, scopes, cache, change)
        extra = self._attributes(g, route)
        if extra is not None:
            ordinary = pd.concat([ordinary, extra], axis=1, verify_integrity=True)
        i = route["id"]
        prefix = f"prop{i}_spread_"
        if not self._needs(prefix):
            return ordinary
        # Divide a fixed aggregate width among all original routes. Projection
        # at refit must never enlarge the share of any surviving route.
        limit = 64 // min(self.budget.max_paths, self._candidate_count)
        table = g.db[route["terminal"]]
        values = []
        joins = []
        if table.clock:
            values.append(f"(m.cut-epoch_ns(d.{col(table.clock)}))/{DAY}")
        links = route["histories"]
        for key in links:
            alias, info, _ = cache[key]
            joins.append(
                f"LEFT JOIN {alias} ON {alias}.cut=m.cut AND {alias}.obj=m.obj"
            )
            values.append(f"coalesce({alias}.n,0)")
        values.extend(
            value(field, "d") for field in payload(table, self.budget.max_fields)
        )
        for key in links:
            alias, info, _ = cache[key]
            values.extend(f"{alias}.v{j}" for j in range(len(info) - 1))
        values = values[:limit]
        if not values:
            return ordinary
        measures = []
        for j, expression in enumerate(values):
            for agg in ("sum", "min", "max", "stddev_pop"):
                k = f"{prefix}{j}_{agg}"
                if self._needs(k):
                    measures.append(f"{agg}(({expression})::DOUBLE) AS {k}")
                    self._lineage[k] = dict(route=i, reduction=agg, source=expression)
        if not measures:
            return ordinary
        frame = g.frame(f"""SELECT m.rid,{",".join(measures)}
             FROM (SELECT DISTINCT rid,cut,obj FROM kr_m{i}) m
             JOIN {table.node} d ON m.obj=d.{col(table.pk)} AND d.__kr_ready<m.cut
             {" ".join(joins)} GROUP BY m.rid""")
        return pd.concat([ordinary, frame], axis=1, verify_integrity=True)


def needs_rates(specs: dict, used: set[str]) -> bool:
    """Check dependencies inherited through the timing feature union too."""
    return any(m.view == "rates" for m in specs.values()) or any(
        k.startswith("labels_rate") for k in used
    )


class StableGraph(vintage.StableReductions, rg.RecoveryGraph):
    """Use consistent edge precision for search and refit."""


def _bounded_support(
    task: Any, train: pd.DataFrame, budget: rc.Budget, **kwargs: Any
) -> dict:
    """Apply a narrower plugin limit to the package's default 4,000-row draws."""
    supports = rc.supports(task, train, budget, **kwargs)
    return {
        key: rc.draw(
            task, train, ids, budget.rows, budget.seed + int(key.endswith("alternate"))
        )
        for key, ids in supports.items()
    }


def run(
    context: Path,
    output: Path,
    *,
    model_backend: str | learners.Learner = learners.DEFAULT_BACKEND,
    threads: int = 4,
    memory: str = "20GiB",
) -> None:
    """Freeze an inner recipe and produce one forecast for each masked key."""
    start = perf_counter()
    output.mkdir(parents=True, exist_ok=False)
    spill = output / "spill"
    src = task_source.ContextTaskSource(context)
    task = src.task
    keys = [task.entity_col, task.time_col]
    learner = backend.resolve(model_backend, threads)
    if not learners.supports(learner, task.definition.kind):
        raise learners.UnsupportedObjective(
            f"{learner.name} does not support {task.definition.kind}"
        )
    learner = backend.Bound(learner)
    binding = dict(learner.binding, requested=backend.provenance(model_backend))
    bounded = learners.bounded(learner)
    limit = learner.max_train_rows
    budget = rc.Budget(rows=limit, screen_rows=limit) if bounded else rc.Budget()
    propagation = Neighborhoods()
    rate_plan = propagation
    events = True
    timings = {}
    profile = features = timing_plan = scale = needed = None
    anchor_plan = None
    selected = None
    for stage in ("inner", "outer"):
        inner = stage == "inner"
        audit = timings[stage + "_learners"] = {}
        learner.fits = []
        timings[stage + "_fits"] = learner.fits
        if inner or selected["chosen"] == "reference":
            anchor, queries, anchor_plan, audit["reference"] = vintage.reference(
                src, stage, spill, threads, memory, learner=learner, frozen=anchor_plan
            )
        gc.collect()
        graph = StableGraph(
            src,
            stage,
            spill,
            threads=threads,
            memory=memory,
            budget=budget,
            needed=needed,
            foundation=bounded,
            history_support=_bounded_support if bounded else None,
        )
        try:
            x, tr, ev, profile = graph.features(
                propagation, profile, events, adaptive=inner, feature_plan=features
            )
            if inner:
                if not queries[keys].equals(ev[keys]):
                    raise ValueError("Misaligned reference")
                scale = request_rates.discover(graph)
            if scale is not None:
                x = request_rates.augment(graph, x, rate_plan, scale)
            frames = {}
            if inner or timing_plan is not None:
                timing_plan, frames = timed_history.blocks(graph, frozen=timing_plan)
            graph.con.close()
            if len(x) != len(tr) + len(ev) or (task.target_col in ev) != inner:
                raise ValueError("Expected training rows followed by masked requests")
            timings[stage + "_rows"] = dict(
                eligible=graph.available, materialized=len(tr), queries=len(ev)
            )
            if inner:
                features = graph.feature_plan
                columns = [
                    k for k in x if x[k].iloc[: len(tr)].nunique(dropna=False) > 1
                ]
                varying = set(columns)
                graph.varying_extras = [k for k in features.specs if k in varying]
                spread = [
                    k
                    for k in columns
                    if k.startswith("prop") and ("_spread_" in k or "_attribute_" in k)
                ]
                groups = rs.views(
                    [k for k in columns if k not in features.specs and k not in spread],
                    propagation.describe()["columns"],
                )
                if spread:
                    groups["neighbors"] = groups["joint"] + spread
            else:
                groups = selected["columns"]
                if (
                    graph.edges != selected["edges"]
                    or graph.categorical != selected["categorical"]
                ):
                    raise ValueError("Feature schema changed across snapshots")
            if not inner:
                graph.text_columns = selected.get("text_columns")
            phase = rs.Phase(src, graph, x, tr, ev, groups, learner, threads, audit)
            options = dict(spill=spill, memory=memory, frames=frames)
            if inner:
                selected = portfolio.select(phase, anchor, **options)
                specs = {k: rs.Candidate(**v) for k, v in selected["specs"].items()}
                needed = {v.support for v in specs.values()}
                used = {
                    c for member in specs.values() for c in rs.fields(member, groups)
                }
                selected["reference_direct"] = groups["base"]
                if selected["chosen"] == "reference":
                    selected["columns"] = {"base": groups["base"]}
                    needed = {"pool"}
                    used = set(groups["base"])
                features = features.restrict(used)
                if not any(m.estimator == "timing" for m in specs.values()):
                    timing_plan = None
                if not needs_rates(specs, used):
                    scale = None
                selected.update(
                    budget=asdict(budget),
                    threads=threads,
                    memory=memory,
                    learner=learner.name,
                    learner_binding=binding,
                    edges=graph.edges,
                    categorical=graph.categorical,
                    reference_plan=anchor_plan,
                    rate_scale=scale,
                    timing=timing_plan,
                    propagation=propagation.describe(),
                    profile=profile,
                    feature_plan=features.describe() if features else None,
                )
                propagation = propagation.restrict(used, features)
                events = frozenset(k for k in used if k.startswith("event"))
                selected["refit_fields"] = sorted(used)
                (output / "selection.json").write_text(
                    json.dumps(selected, indent=2, allow_nan=False) + "\n"
                )
            elif selected["chosen"] == "reference":
                if not queries[keys].equals(ev[keys]):
                    raise ValueError("Misaligned outer reference")
                direct = phase.predict(rs.Candidate("base", "pool"))
                frame = queries[keys].assign(
                    prediction=portfolio.reference(phase, anchor, direct)
                )
            else:
                preds = {
                    k: portfolio.predict_member(phase, v, **options)
                    for k, v in specs.items()
                }
                frame = ev[keys].assign(
                    prediction=fast.blend(preds, selected["weights"])
                )
            learner.verify()
            del phase, tr, ev, x, frames, options
        finally:
            graph.con.close()
            graph.backing.cleanup()
        del graph
        gc.collect()
    if frame.duplicated(keys).any() or not np.isfinite(frame.prediction).all():
        raise ValueError("Invalid prediction output")
    frame.to_parquet(output / "predictions.parquet", index=False)
    sources = [
        Path(file)
        for file in [__file__, vintage.__file__, portfolio.__file__, backend.__file__]
    ]
    receipt = dict(
        profile="inductive-v9",
        heldout_targets_used=False,
        status="completed",
        context_sha256=src.identity_digest,
        predictions_sha256=fast.digest(output / "predictions.parquet"),
        source_hashes={p.name: fast.digest(p) for p in sources},
        timings=timings,
        stages=selected,
        elapsed_seconds=perf_counter() - start,
    )
    (output / "portable-results.json").write_text(
        json.dumps(receipt, indent=2, allow_nan=False) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--context", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--model-backend", default=learners.DEFAULT_BACKEND)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--memory", default="20GiB")
    args = parser.parse_args()
    run(
        args.context,
        args.output,
        threads=args.threads,
        memory=args.memory,
        model_backend=args.model_backend,
    )
