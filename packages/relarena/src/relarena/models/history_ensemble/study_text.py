"""Study text representations and cross-fitted predictions from eligible studies."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.sparse import csr_matrix, hstack
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.preprocessing import normalize

from .history import numbers, take


def study_docs(db: dict[str, pd.DataFrame]) -> list[np.ndarray]:
    """Assemble titles, descriptions, conditions, interventions and sponsors."""
    s = db["studies"]
    n = len(s)
    index = np.arange(n)
    terms = {}
    for name, key in [
        ("conditions", "condition_id"),
        ("interventions", "intervention_id"),
        ("sponsors", "sponsor_id"),
    ]:
        link = db[name + "_studies"][["nct_id", key]].copy()
        cat = db[name]
        col = "mesh_term" if name != "sponsors" else "name"
        source = cat[col].fillna("").str.lower().str.replace(r"\W+", "_", regex=True)
        link["term"] = link[key].map(source)
        group = link.dropna(subset=["term"]).groupby("nct_id").term.agg(" ".join)
        terms[name] = group.reindex(index, fill_value="").to_numpy()
    brief = s.brief_title.fillna("").str.lower()
    title = brief + " " + s.official_title.fillna("").str.lower()
    general = (
        title
        + " "
        + s.brief_summaries.fillna("").str.lower().str.slice(0, 2500)
        + " "
        + s.detailed_descriptions.fillna("").str.lower().str.slice(0, 1200)
    )
    meta = (
        s.source.fillna("")
        + " "
        + s.phase.fillna("")
        + " "
        + pd.Series(terms["conditions"])
        + " "
        + pd.Series(terms["interventions"])
        + " "
        + pd.Series(terms["sponsors"])
    )
    return [title.to_numpy(), general.to_numpy(), meta.to_numpy()]


def vectorize(
    docs: list[np.ndarray], train_ids: np.ndarray, ids: np.ndarray
) -> csr_matrix:
    # Fit vocabulary and IDF on eligible fitting studies. Each query transforms
    # independently.
    """Fit the text vocabulary and document weights on historical fitting studies."""
    train_ids = np.unique(train_ids)
    views = []
    for i, (texts, weight) in enumerate(zip(docs, [1.25, 1.0, 1.4])):
        vector = TfidfVectorizer(
            ngram_range=(1, 2),
            min_df=2,
            max_features=60000 if i < 2 else 35000,
            sublinear_tf=True,
            dtype=np.float32,
            strip_accents="unicode",
        )
        vector.fit(texts[train_ids])
        views.append(vector.transform(texts[ids]) * weight)
    return normalize(hstack(views, format="csr"), copy=False)


def linear_predictions(
    X: csr_matrix, y: np.ndarray, Xq: csr_matrix, binary: bool
) -> np.ndarray:
    """Predict outcomes from penalized linear models of study text."""
    if binary:
        if np.unique(y).size == 1:
            return np.full(Xq.shape[0], y[0], dtype=float)
        m = LogisticRegression(C=2.0, max_iter=150, random_state=0)
        m.fit(X, y)
        return m.predict_proba(Xq)[:, 1]
    m = Ridge(alpha=2.0, solver="lsqr", max_iter=150)
    m.fit(X, y)
    return m.predict(Xq)


def knn_values(X: csr_matrix, y: np.ndarray, Q: csr_matrix) -> np.ndarray:
    """Summarize the responses of similar historical documents."""
    n_query = Q.shape[0]
    res = np.empty((n_query, 4))
    k = min(32, len(y))
    for a in range(0, n_query, 128):
        sim = (Q[a : a + 128] @ X.T).toarray()
        near = np.argpartition(sim, -k, axis=1)[:, -k:]
        sim = np.take_along_axis(sim, near, axis=1)
        val = y[near]
        weights = np.exp((sim - sim.max(axis=1, keepdims=True)) * 8)
        row = np.arange(len(sim))
        ordered = np.argsort(val, axis=1)
        w = np.take_along_axis(weights, ordered, axis=1)
        vals = np.take_along_axis(val, ordered, axis=1)
        med = (w.cumsum(axis=1) >= w.sum(axis=1, keepdims=True) * 0.5).argmax(axis=1)
        res[a : a + len(sim)] = np.stack(
            [
                (weights * val).sum(axis=1) / weights.sum(axis=1),
                vals[row, med],
                val[row, sim.argmax(axis=1)],
                sim.max(axis=1),
            ],
            axis=1,
        )
    return res


def text_pair(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    train_ids: np.ndarray,
    train_dates: pd.Series,
    y: np.ndarray,
    query_ids: np.ndarray,
    seed: int,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Fit historical text features with labels mature by each fitting anchor."""
    docs = study_docs(db)
    ids = np.r_[train_ids, query_ids]
    xx = vectorize(docs, train_ids, ids)
    X = xx[: len(y)]
    Q = xx[len(y) :]
    binary = task.task_type.name == "BINARY_CLASSIFICATION"
    attrs = db["studies"]
    en = take(numbers(attrs.enrollment), train_ids)
    en = np.nan_to_num(en, nan=50.0).clip(1)
    target = y if binary else np.log1p(y)
    ys = (
        [target]
        if binary
        else [target, np.log1p(y / en * 1000), np.log1p(y / np.sqrt(en))]
    )
    out = np.full((len(y), len(ys) * 5), np.nan, dtype="float32")
    outq = np.zeros((len(query_ids), out.shape[1]), dtype="float32")
    dates = pd.DatetimeIndex(train_dates)
    maturity = dates + task.timedelta
    folds = [
        (np.flatnonzero(maturity <= anchor), np.flatnonzero(dates == anchor))
        for anchor in dates.unique().sort_values()
    ]
    for i, yy in enumerate(ys):

        def fit_predict(ix: np.ndarray, A: csr_matrix) -> np.ndarray:
            lin = linear_predictions(X[ix], yy[ix], A, binary)
            kn = knn_values(X[ix], yy[ix], A)
            return np.column_stack([lin, kn])

        for fit, valid in folds:
            if len(fit):
                out[valid, 5 * i : 5 * (i + 1)] = fit_predict(fit, X[valid])
        outq[:, 5 * i : 5 * (i + 1)] = fit_predict(np.arange(len(y)), Q)
    dims = 48
    svd = TruncatedSVD(n_components=dims, random_state=seed, n_iter=5)
    z = svd.fit_transform(X)
    zq = svd.transform(Q)
    names = [f"text_super_{i}" for i in range(out.shape[1])] + [
        f"text_axis_{i}" for i in range(dims)
    ]
    return pd.DataFrame(np.column_stack([out, z]), columns=names), pd.DataFrame(
        np.column_stack([outq, zq]), columns=names
    )
