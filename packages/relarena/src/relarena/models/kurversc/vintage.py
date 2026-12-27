"""Direct multi-horizon forecasts from observations frozen at a historical origin."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
from kurversc import fast_graph, learners, recovery_context
from kurversc.task_source import ContextTaskSource

from . import backend


class StableReductions:
    """Keep ratio operands in the same precision on both sides of the spill boundary."""

    def compact(self, frame: pd.DataFrame) -> pd.DataFrame:
        """Cast in-memory blocks just as the spill engine does."""
        block = super().compact(frame)
        values = {}
        for k in block:
            if k in self.categorical:
                values[k] = block[k]
                continue
            data = block[k].to_numpy(dtype=np.float32, na_value=np.nan, copy=False)
            # Parallel sums and variances of constants can leave nonzero
            # residuals. A tree can split them even after a float32 cast.
            # Apply one absolute zero tolerance to every computed block.
            residue = (data != 0) & (np.abs(data) < 1e-12)
            infinite = np.isinf(data)
            if residue.any() or infinite.any():
                data = data.copy()
                data[residue] = 0
                data[infinite] = np.nan
            values[k] = data
        return pd.DataFrame(values, index=block.index, copy=False)


class OriginGraph(StableReductions, fast_graph.SharedGraph):
    """Construct training vintages before seeing any requests for prediction."""

    label_budget = 16384

    def requests(self) -> tuple[pd.DataFrame, pd.DataFrame]:
        """Align all feature lookups to a known observation boundary."""
        train, evaluation = super().requests()
        t = self.task
        boundary = pd.Timestamp(self.source.manifest[self.phase + "_cutoff"])
        # The benchmark separates snapshots by a fixed forecast interval.
        span = pd.Timestamp(self.source.manifest["outer_cutoff"]) - pd.Timestamp(
            self.source.manifest["inner_cutoff"]
        )
        leads = (pd.Timedelta(0), span / 2, span)
        ids = recovery_context.draw(
            t, train, np.arange(len(train)), self.label_budget, 0
        )
        sample = train.iloc[ids]
        repeated = pd.concat([sample] * len(leads), ignore_index=True)
        times = pd.concat(
            [sample[t.time_col] - d for d in leads]
            + [evaluation[t.time_col].clip(upper=boundary)],
            ignore_index=True,
        )
        origins = pd.concat(
            [repeated[t.time_col], evaluation[t.time_col]], ignore_index=True
        )
        self.delay = ((origins - times) / t.timedelta).to_numpy(dtype="float32")
        if (self.delay < 0).any() or times.gt(boundary).any():
            raise ValueError("Invalid observation clock")
        self.n = len(times)
        frame = pd.DataFrame(
            dict(
                rid=np.arange(self.n),
                entity=pd.concat(
                    [repeated[t.entity_col], evaluation[t.entity_col]],
                    ignore_index=True,
                ).astype("int64"),
                cut=times.astype("datetime64[ns]").astype("int64"),
            )
        )
        self.sql("DROP TABLE IF EXISTS ordered_q")
        self.sql("DROP TABLE q")
        self.con.register("origin_keys", frame)
        self.sql("CREATE TEMP TABLE q AS SELECT * FROM origin_keys")
        if self.n > 180000:
            self.sql(
                "CREATE TEMP TABLE ordered_q AS SELECT *,row_number() OVER "
                "(ORDER BY entity,rid)-1 AS seq FROM q ORDER BY entity,rid"
            )
        self.full = train
        self.observation = times
        return repeated, evaluation

    def roots(self) -> pd.DataFrame:
        """Age features avoid encoding identifiers and arbitrary text categories."""
        import pyarrow as pa
        from kurversc.fast_graph import DAY, col

        root = self.root
        fields = [
            f.name
            for f in root.schema
            if pa.types.is_timestamp(f.type) and f.name not in {root.pk, *root.parents}
        ][:8]
        if not fields:
            return pd.DataFrame(index=range(self.n))
        terms = []
        for i, k in enumerate(fields):
            clock = f"epoch_ns(a.{col(k)})"
            terms.append(
                f"CASE WHEN {clock}<q.cut THEN (q.cut-{clock})/{DAY} END "
                f"AS observed_age_{i}"
            )
        return self.frame(
            f"SELECT q.rid, {', '.join(terms)} FROM q LEFT JOIN {root.node} a "
            f"ON a.{col(root.pk)}=q.entity AND a.__kr_ready < q.cut"
        ).add(self.delay * self.days, axis=0)

    def trajectory(self) -> pd.DataFrame:
        """Compare each released target with other outcomes released then.

        Compute norms before the join. No request contributes to the reference
        population. All aggregate windows end at the row's observation time.
        """
        terms = []
        for col in ("centered", "normalized", "percentile"):
            for w in (3, 5, 10):
                for agg in ("avg", "min", "max", "stddev_samp"):
                    terms.append(
                        f"{agg}({col}) filter(where seq<={w}) as {col}_{w}_{agg}"
                    )
        return self.frame(f"""
            WITH scored AS (
                SELECT entity, ready, y - avg(y) OVER h AS centered,
                    coalesce((y-avg(y) OVER h)/nullif(stddev_pop(y) OVER h,0),0)
                      AS normalized,
                    percent_rank() OVER (PARTITION BY ready ORDER BY y) AS percentile
                FROM historical_labels WINDOW h AS (PARTITION BY ready)
            ), recent AS (
                SELECT q.rid, s.*,
                    row_number() OVER (PARTITION BY q.rid ORDER BY s.ready DESC) AS seq
                FROM q LEFT JOIN scored s ON q.entity=s.entity AND s.ready<=q.cut
            )
            SELECT rid, {", ".join(terms)}
            FROM recent WHERE seq<=10 GROUP BY rid
        """).astype("float32")


def age_average(
    augmented: np.ndarray, fresh: np.ndarray, delay: np.ndarray
) -> np.ndarray:
    """Discount a fresh-only fit by the age in prediction horizons.

    Use inverse root duration as a conservative reliability proxy for
    forecasts made from older information. Each row uses its own clock.
    """
    d = np.asarray(delay, dtype=float)
    if (
        np.any(d < 0)
        or not np.isfinite(d).all()
        or not (d.shape == augmented.shape == fresh.shape)
    ):
        raise ValueError("Expected aligned finite nonnegative forecast delays")
    return augmented + (fresh - augmented) / (1 + np.sqrt(1 + d))


def reference(
    source: ContextTaskSource,
    stage: str,
    spill: Path,
    threads: int,
    memory: str,
    *,
    learner: learners.Learner,
    frozen: dict | None = None,
) -> tuple[np.ndarray, pd.DataFrame, dict, dict]:
    """Bag shallow and deep models over ordinary and standardized histories."""
    from kurversc.recovery_search import digest_rows

    graph = OriginGraph(source, stage, spill, threads=threads, memory=memory)
    limit = backend.context_limit(learner)
    if limit is not None:
        graph.label_budget = limit // 3
    try:
        x, tr, ev = graph.materialize()
        history = graph.trajectory()
        graph.con.close()
        t = source.task
        n = len(tr)
        kind = t.definition.kind
        x = pd.concat([x, pd.Series(graph.delay, name="delay")], axis=1, copy=False)
        matrix = pd.DataFrame({k: f[k] for f in [x, history] for k in f}, copy=False)
        if frozen is None:
            cols = [k for k in matrix if matrix[k].iloc[:n].nunique(dropna=False) > 1]
            plan = dict(columns=cols, edges=graph.edges)
        else:
            plan = frozen
            cols = plan["columns"]
            if graph.edges != plan["edges"]:
                raise ValueError("Changed vintage paths")
        predictions = []
        direct = [k for k in cols if k in x]
        for seed, (depth, keys) in enumerate(
            [(5, direct), (7, cols), (5, cols), (7, direct)]
        ):
            recipe = backend.Profile(
                learner,
                dict(
                    depth=depth,
                    learning_rate=0.055,
                    iterations=240,
                    l2_leaf_reg=10,
                ),
            )
            end = n if seed < 2 else n // 3
            predict = recipe.fit(
                matrix.iloc[:end][keys].reset_index(drop=True),
                tr[t.target_col].iloc[:end].reset_index(drop=True),
                kind=kind,
                categorical=[],
                seed=seed,
            )
            values = []
            for i in range(n, len(matrix), 8192):
                batch = matrix.iloc[i : i + 8192][keys].reset_index(drop=True)
                values.append(backend.validate(predict(batch), len(batch), kind))
            predictions.append(np.concatenate(values))
        ids = recovery_context.draw(
            t, graph.full, np.arange(len(graph.full)), graph.label_budget, 0
        )
        info = dict(
            rows=n,
            sampled_labels=len(ids),
            eligible=len(graph.full),
            queries=len(ev),
            columns=len(cols),
            rows_sha256=digest_rows(ids),
            learner=learner.name,
            depths=[5, 7, 5, 7]
            if getattr(learner, "accepts_tree_options", False)
            else None,
            training_rows=[n, n, n // 3, n // 3],
            lead_fractions=[0, 0.5, 1],
        )
        delay = graph.delay[n:]
        info.update(late_queries=int((delay > 0).sum()), max_delay=float(delay.max()))
        result = age_average(
            np.mean(predictions[:2], axis=0), np.mean(predictions[2:], axis=0), delay
        )
        return result, ev, plan, info
    finally:
        graph.con.close()
        graph.backing.cleanup()
