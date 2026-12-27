"""Generic forecast alternatives. Every fit uses mature labels on the supplied split."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Any

import numpy as np
import pandas as pd
from kurversc import (
    adaptive_search,
    compact_history,
    extended_history,
    fast,
    fast_graph,
    frozen_base,
    learners,
    modeling,
    recovery_text,
    signal_challengers,
    zero_aware_regression,
)
from kurversc import (
    recovery_context as rc,
)
from kurversc import (
    recovery_search as rs,
)

from . import backend
from .vintage import StableReductions


class StableHistory(StableReductions, frozen_base.FrozenBaseGraph):
    """Keep the projection on the same arithmetic path as the ordinary fits."""


def numeric_rank(phase: rs.Phase) -> list[str]:
    """Freeze a compact direct graph for lower-variance, wider-history fits."""
    t = phase.source.task
    cols = [
        c
        for c in phase.groups["base"]
        if c not in phase.graph.categorical
        and pd.api.types.is_numeric_dtype(phase.x[c])
    ]
    ids = phase.graph.positions["pool"]
    if not cols:
        return []
    sample = phase.x.iloc[ids, phase.x.columns.get_indexer(cols)].reset_index(drop=True)
    try:
        return compact_history.select_numeric(
            t,
            sample,
            phase.train.iloc[ids].reset_index(drop=True),
            learner=phase.learner,
            threads=phase.threads,
            seed=phase.graph.budget.seed,
        )
    except ValueError as exc:
        if str(exc) != "No usable feature ranking":
            raise
        return []


def extended(
    phase: rs.Phase, cols: list[str], *, memory: str, spill: Path
) -> np.ndarray:
    """Uniform fivefold row budget on a compact, frozen feature set."""
    src = phase.source
    task = src.task
    budget = phase.graph.budget
    plan = extended_history.HistoryPlan(
        tuple(cols), 5 * budget.rows, 5, False, budget.seed
    )

    def history(
        task: Any, train: pd.DataFrame, *args, **kwargs
    ) -> dict[str, np.ndarray]:
        return extended_history.history_positions(task, train, plan)

    graph = StableHistory(
        src,
        phase.graph.phase,
        spill,
        history_support=history,
        threads=phase.threads,
        memory=memory,
        frozen_columns=cols,
        frozen_edges=phase.graph.edges,
        budget=budget,
    )
    try:
        x, tr, ev = graph.materialize()
        graph.con.close()
        keys = [task.entity_col, task.time_col]
        if not ev[keys].equals(phase.evaluation[keys]):
            raise ValueError("Misaligned extended history")

        def windows(learner: learners.Learner) -> tuple[list[np.ndarray], dict]:
            return extended_history.predict_windows(
                task,
                x,
                tr,
                plan,
                learner,
                positions=graph.positions,
                threads=phase.threads,
            )

        values, log = windows(phase.learner)
        if getattr(phase.learner, "accepts_tree_options", False):
            extra, receipts = windows(backend.regularized(phase.learner))
            values.extend(extra)
            log.update(
                {k.replace("primary_", "regularized_"): v for k, v in receipts.items()}
            )
        phase.audit["extended"] = log
        return np.mean(values, axis=0)
    finally:
        graph.con.close()
        graph.backing.cleanup()


def hurdle(phase: rs.Phase, cols: list[str], support: str) -> np.ndarray:
    """A point mass at zero plus conditional quantiles for positive responses."""
    ids = phase.graph.positions[support]
    x = phase.x[cols]
    y = phase.train[phase.source.task.target_col].iloc[ids].reset_index(drop=True)
    model = zero_aware_regression.ZeroAwareQuantileRegressor(
        iterations=300,
        depth=6,
        learning_rate=0.05,
        l2_leaf_reg=10,
        quantiles=(0.01, 0.05, 0.1, 0.2, 0.3, 0.4, 0.5, 0.75, 0.95),
        learner=phase.learner,
        random_state=phase.graph.budget.seed,
        thread_count=phase.threads,
    )
    model.fit(x.iloc[ids].reset_index(drop=True), y, cat_features=[])
    phase.audit["hurdle"] = dict(
        model.fit_audit_,
        support=support,
        rows_sha256=rs.digest_rows(phase.graph.support[support]),
    )
    return np.concatenate(
        [
            model.predict(x.iloc[i : i + 8192].reset_index(drop=True))
            for i in range(len(phase.train), len(x), 8192)
        ]
    )


def text_features(
    phase: rs.Phase,
    graph: fast_graph.SharedGraph,
    train: pd.DataFrame,
    queries: pd.DataFrame,
) -> tuple[np.ndarray, dict]:
    """Learn a vocabulary and numeric projection on mature rows only."""
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer

    task = phase.source.task
    keys = [task.entity_col, task.time_col]
    kind = task.definition.kind
    seed = phase.graph.budget.seed
    limit = backend.context_limit(phase.learner) or 100000
    ready = (
        train[task.label_available_at]
        if task.label_available_at
        else train[task.time_col] + task.timedelta
    )
    origin = queries[task.time_col].min()
    if (
        train.empty
        or queries.empty
        or not ready.le(origin).all()
        or not train[task.time_col].lt(origin).all()
    ):
        raise ValueError("Text inputs must be mature")
    sampled, y = modeling.sample_training_rows(
        train[keys], train[task.target_col], task=kind, limit=limit, random_state=seed
    )
    frozen = getattr(phase.graph, "text_columns", None)
    frame = recovery_text.parent_text(graph, sampled, columns=frozen)
    columns = frozen or signal_challengers.select_text_columns(
        frame, list(frame), np.ones(len(frame), dtype=bool)
    )
    if not columns:
        raise signal_challengers.ChallengerUnavailable(
            "No reusable parent text columns"
        )
    words = TfidfVectorizer(
        max_features=16384,
        ngram_range=(1, 2),
        min_df=2,
        max_df=0.98,
        sublinear_tf=True,
        strip_accents="unicode",
        dtype=np.float32,
    )
    try:
        tokens = words.fit_transform(signal_challengers.documents(frame, columns))
    except ValueError as exc:
        if "empty vocabulary" in str(exc) or "After pruning" in str(exc):
            raise signal_challengers.ChallengerUnavailable(str(exc)) from exc
        raise
    width = min(128, min(tokens.shape) - 1)
    if width < 1:
        raise signal_challengers.ChallengerUnavailable("No varying terms")
    transform = TruncatedSVD(n_components=width, random_state=seed).fit(tokens)

    def encode(data: Any) -> pd.DataFrame:
        return pd.DataFrame(
            transform.transform(data), columns=[f"term_{i}" for i in range(width)]
        )

    x = encode(tokens)
    if not x.nunique().gt(1).any():
        raise signal_challengers.ChallengerUnavailable("No varying text dimensions")
    predict = phase.learner.fit(
        x, y.reset_index(drop=True), kind=kind, categorical=[], seed=seed
    )
    values = []
    for start in range(0, len(queries), 8192):
        batch = recovery_text.parent_text(
            graph, queries.iloc[start : start + 8192], columns=columns
        )
        features = encode(words.transform(signal_challengers.documents(batch, columns)))
        values.append(backend.validate(predict(features), len(batch), kind))
    return np.concatenate(values), dict(
        learner=phase.learner.name,
        columns=list(columns),
        training_rows=len(x),
        vocabulary_size=len(words.vocabulary_),
        dimensions=width,
        row_limit=limit,
    )


def text_prediction(phase: rs.Phase) -> np.ndarray | None:
    """Fit the vocabulary on a bounded sample of mature parent rows only."""
    task = phase.source.task
    with TemporaryDirectory() as tmp:
        graph = fast_graph.SharedGraph(
            phase.source,
            phase.graph.phase,
            Path(tmp) / "spill",
            threads=phase.threads,
            memory="2GiB",
        )
        try:
            # Use the complete mature ledger, even when tabular supports are sampled.
            tr, ev = graph.requests()
            keys = [task.entity_col, task.time_col]
            if not phase.evaluation[keys].equals(ev[keys]):
                raise ValueError("Misaligned text forecasts")
            values, audit = text_features(phase, graph, tr, ev[keys])
            phase.audit["text"] = audit
            return values
        except signal_challengers.ChallengerUnavailable as error:
            phase.audit["text"] = {"unavailable": str(error)}
            return None
        finally:
            graph.con.close()
            graph.backing.cleanup()


def histogram(phase: rs.Phase, cols: list[str], support: str) -> np.ndarray:
    """Estimate an empirical conditional CDF on quartile cells.

    Separate ties on a quartile boundary from the intervals on its two
    sides. Within each cell use the observed training distribution.
    """
    ids = phase.graph.positions[support]
    y = phase.train[phase.source.task.target_col].to_numpy(dtype=float)[ids]
    cuts = np.unique(np.quantile(y, [0.25, 0.5, 0.75], method="inverted_cdf"))
    raw = np.searchsorted(cuts, y, "left") + np.searchsorted(cuts, y, "right")
    _, labels = np.unique(raw, return_inverse=True)
    cells = [np.sort(y[labels == i]) for i in np.unique(labels)]
    n = len(phase.train)
    phase.audit["histogram"] = dict(
        support=support,
        rows=len(y),
        cuts=cuts.tolist(),
        counts=[len(c) for c in cells],
        rows_sha256=rs.digest_rows(phase.graph.support[support]),
    )
    if len(cells) == 1:
        return np.full(len(phase.evaluation), np.median(y))
    matrix = phase.x[cols]
    probability = backend.cells(
        phase.learner,
        matrix.iloc[ids].reset_index(drop=True),
        labels,
        categorical=[i for i, k in enumerate(cols) if k in phase.graph.categorical],
        seed=phase.graph.budget.seed,
    )
    values = []
    for i in range(n, len(matrix), 8192):
        p = probability(matrix.iloc[i : i + 8192].reset_index(drop=True))
        cdf = p.cumsum(axis=1)
        index = (cdf < 0.5).sum(axis=1)
        medians = np.empty(len(p))
        for j, cell in enumerate(cells):
            use = index == j
            # Invert the local empirical CDF at the required probability.
            before = cdf[use, j] - p[use, j]
            q = (0.5 - before) / p[use, j]
            at = np.clip(np.ceil(len(cell) * q).astype(int) - 1, 0, len(cell) - 1)
            medians[use] = cell[at]
        values.append(medians)
    return np.concatenate(values)


def timing(phase: rs.Phase, spec: rs.Candidate, frames: dict) -> np.ndarray:
    """Regularize the same augmented graph under either training loss."""
    from kurversc import fast_search

    cols = phase.groups[spec.view]
    blocks = [phase.x[cols], frames["wait"], frames["tempo"]]
    matrix = pd.DataFrame({k: block[k] for block in blocks for k in block}, copy=False)
    if len(matrix.columns) != sum(len(b.columns) for b in blocks) or any(
        not b.index.equals(matrix.index) for b in blocks
    ):
        raise ValueError("Inconsistent event timing features")
    ids = phase.graph.positions[spec.support]
    values, phase.audit["timing"] = fast_search.predict(
        backend.regularized(phase.learner),
        phase.source.task,
        matrix,
        phase.train,
        list(matrix),
        phase.graph.categorical,
        ids,
        fast_search.Budget(len(ids), query_batch=8192, seed=phase.graph.budget.seed),
    )
    return values


def predict_member(
    phase: rs.Phase, spec: rs.Candidate, *, memory: str, spill: Path, frames: dict
) -> np.ndarray:
    """Use the identical member implementation for validation and final refit."""
    if spec.estimator == "extended":
        return extended(phase, phase.groups[spec.view], memory=memory, spill=spill)
    if spec.estimator == "hurdle":
        return hurdle(phase, phase.groups[spec.view], spec.support)
    if spec.estimator == "histogram":
        return histogram(phase, phase.groups[spec.view], spec.support)
    if spec.estimator == "timing":
        return timing(phase, spec, frames)
    if spec.estimator == "text":
        pred = text_prediction(phase)
        if pred is None:
            raise ValueError("Selected parent text features became unavailable")
        return pred
    if spec.estimator == "relative":
        return supported_rate(phase, spec)
    return phase.predict(spec)


def supported_rate(
    phase: rs.Phase, spec: rs.Candidate, screen: np.ndarray | None = None
) -> np.ndarray:
    """Keep the inverse log offset inside the training range of the denominator.

    Tree predictions are constant beyond the observed feature range. Apply
    the same flat extension to the offset used to reconstruct amounts.
    """
    g = phase.graph
    ids = g.positions[("screen_" if screen is not None else "") + spec.support]
    scale = g.exposure[ids]
    known = scale[np.isfinite(scale) & (scale > 0)]
    if not len(known):
        return phase.predict(spec, screen=screen)
    lower, upper = float(known.min()), float(known.max())
    original = g.exposure
    try:
        g.exposure = np.where(
            np.isfinite(original) & (original > 0),
            np.clip(original, lower, upper),
            original,
        )
        values = phase.predict(spec, screen=screen)
        name = ("screen/" if screen is not None else "fit/") + spec.name
        phase.audit[name]["scale_limits"] = [lower, upper]
        return values
    finally:
        g.exposure = original


def reference(phase: rs.Phase, anchor: np.ndarray, direct: np.ndarray) -> np.ndarray:
    """Normalize the three weights jointly, discounting fresh fits once.

    Relative weights for multi-age, fresh and direct predictions are
    sqrt(1 + delay), one and two. The first pair is already normalized.
    """
    t = phase.source.task
    cutoff = pd.Timestamp(phase.source.manifest[phase.graph.phase + "_cutoff"])
    delay = (phase.evaluation[t.time_col] - cutoff) / t.timedelta
    return anchor + (direct - anchor) * 2 / (3 + np.sqrt(1 + delay.to_numpy(float)))


def select(
    phase: rs.Phase, anchor: np.ndarray, *, memory: str, spill: Path, frames: dict
) -> dict:
    """Choose one proposal using calibration entities. Confirm it only once."""
    from kurversc import fast_selection

    ev = phase.evaluation
    task = phase.source.task
    g = phase.graph
    budget = g.budget
    binary = task.definition.kind == "classification"
    sign = 1 if binary else -1
    y = ev[task.target_col].to_numpy(float)
    cal = fast_selection.calibration_mask(ev[task.entity_col].to_numpy())
    screen = np.flatnonzero(cal)
    if len(screen) > budget.screen_queries:
        screen = np.sort(
            np.random.default_rng(budget.seed).choice(
                screen, budget.screen_queries, replace=False
            )
        )
    if len(screen) < 2 or (binary and np.unique(y[screen]).size < 2):
        return dict(
            chosen="reference",
            weights={"reference": 1.0},
            specs={},
            columns={},
            gate=dict(accepted=False, reason="insufficient_calibration"),
        )
    C = rs.Candidate
    menu = list(
        rs.unique(
            rs.menu(
                task.definition.kind,
                g.foundation,
                rates="rates" in phase.groups,
                ordered=learners.can_order(phase.learner),
            ),
            phase.groups,
            g.support,
        )
    )
    scores = {
        c.name: float(
            phase.source.metric(
                y[screen],
                supported_rate(phase, c, screen=screen)
                if c.estimator == "relative"
                else phase.predict(c, screen=screen),
            )
        )
        for c in menu
    }
    leaders = sorted(menu, key=lambda c: -sign * scores[c.name])[: budget.finalists]
    shortlist = list(
        rs.unique(
            [C("base", "pool"), C("base", "recent", False), *leaders],
            phase.groups,
            g.support,
        )
    )
    registry = {}
    cache = {}

    def forecast(c: rs.Candidate) -> np.ndarray:
        if c.name not in cache:
            registry[c.name] = c
            cache[c.name] = predict_member(
                phase, c, memory=memory, spill=spill, frames=frames
            )
        return cache[c.name]

    def score(v: np.ndarray) -> float:
        return float(phase.source.metric(y[cal], v[cal]))

    def blend(specs: list[rs.Candidate]) -> dict[str, float]:
        preds = {c.name: forecast(c) for c in specs}
        info = fast.select(phase.source, ev.loc[cal], rc.subset(preds, cal))
        return info["weights"]

    def average(a: dict, b: dict, fraction: float) -> dict[str, float]:
        return {
            k: (1 - fraction) * a.get(k, 0) + fraction * b.get(k, 0)
            for k in dict.fromkeys([*a, *b])
        }

    candidates = {}

    def add(name: str, weights: dict) -> None:
        values = fast.blend({k: cache[k] for k in weights}, weights)
        candidates[name] = (score(values), weights, values)

    def best() -> str:
        return max(candidates, key=lambda k: sign * candidates[k][0])

    final = {c.name: score(forecast(c)) for c in shortlist}
    top = sorted(shortlist, key=lambda c: -sign * final[c.name])[: budget.finalists]
    add("graph", blend(top))
    lead = max(top, key=lambda c: candidates["graph"][1][c.name])
    # The same compact ranking also supports window ensembles and longer fits.
    ranked = numeric_rank(phase)
    if ranked:
        phase.groups["ranked"] = ranked
    # Keep the same numeric, compact and timing alternatives for both losses.
    full = phase.groups["joint"] + g.varying_extras
    phase.groups["compact"] = adaptive_search.rank_columns(
        phase.x,
        phase.train[task.target_col],
        g.positions["screen_pool"],
        full,
        budget.seed,
    )[:128]
    for group in ("ranked", "compact"):
        if group in phase.groups:
            members = list(
                rs.unique(
                    [C(group, w) for w in ("recent", "five", "pool")],
                    phase.groups,
                    g.support,
                )
            )
            add(group, blend(members))
    if ranked and not g.foundation and g.available > budget.rows:
        c = C("ranked", "pool", True, "extended")
        add("extended", blend([c]))
    if {"tempo", "wait"} <= set(frames):
        phase.groups["timing"] = list(
            dict.fromkeys(k for c in top for k in rs.fields(c, phase.groups))
        )
        c = C("timing", lead.support, True, "timing")
        add("timing", blend([c]))
    if "neighbors" in phase.groups:
        add("neighbors", blend([C("neighbors", "pool")]))
    classify = learners.supports(phase.learner, "classification")
    if not binary and (
        classify or learners.supports(phase.learner, "multiclass_classification")
    ):
        view = "neighbors" if "neighbors" in phase.groups else "joint"
        add("histogram", blend([C(view, "pool", True, "histogram")]))
    if not binary and classify:
        ys = phase.train[task.target_col].iloc[g.positions[lead.support]]
        if ranked and (ys >= 0).all() and min((ys == 0).sum(), (ys > 0).sum()) >= 20:
            add("hurdle", blend([C("ranked", lead.support, True, "hurdle")]))
    text = text_prediction(phase)
    if text is not None:
        c = C("base", "pool", True, "text")
        registry[c.name] = c
        cache[c.name] = text
        add("text", {c.name: 1.0})

    # Greedy ensemble selection with replacement. The calibration error
    # determines both the stopping point and the multiplicity of each vote.
    singles = list(candidates)
    steps = [best()]
    for count in range(2, 5):
        prev = steps[-1]
        old = candidates[prev]
        trials = {
            k: score(old[2] + (candidates[k][2] - old[2]) / count) for k in singles
        }
        k = max(trials, key=lambda name: sign * trials[name])
        if sign * (trials[k] - old[0]) <= 1e-12:
            break
        name = prev + "+" + k
        add(name, average(old[1], candidates[k][1], 1 / count))
        steps.append(name)
    nominee = best()
    _, weights, prediction = candidates[nominee]
    direct = forecast(C("base", "pool"))
    control = reference(phase, anchor, direct)
    gate = rc.admit(
        phase.source, ev, {"reference": control}, {"nominee": prediction}, cal
    )
    selected = {k: registry[k] for k in weights} if gate["accepted"] else {}
    result = dict(
        chosen=nominee if selected else "reference",
        reference_scores={
            stage: float(phase.source.metric(y[mask], control[mask]))
            for stage, mask in [("full", np.ones(len(y), bool)), ("confirmation", ~cal)]
            if mask.any() and (not binary or len(np.unique(y[mask])) == 2)
        },
        nominee=nominee,
        ensemble_path=steps,
        calibration_scores={k: v[0] for k, v in candidates.items()},
        screen=scores,
        screen_rows=len(screen),
        finalists=final,
        gate=gate,
        nominee_weights=weights,
        weights=weights if selected else {"reference": 1.0},
        specs={k: asdict(c) for k, c in selected.items()},
        columns={c.view: phase.groups[c.view] for c in selected.values()},
        text_columns=phase.audit.get("text", {}).get("columns"),
    )
    print("decision", result["chosen"], gate["reason"], flush=True)
    return result
