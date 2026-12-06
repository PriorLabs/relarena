"""Forecast reporting and outcomes for active clinical trials at each site."""

from __future__ import annotations

import numpy as np
import pandas as pd
from relbench.base import EntityTask
from scipy.special import expit, logit
from sklearn.decomposition import TruncatedSVD

from .clinical import SiteForecaster, adverse_table, study_history
from .estimators import pfn_predict
from .history import DAY, seconds
from .study_neighbors import StudyNeighbors
from .study_text import study_docs, vectorize


class BinaryTask:
    """Provide the binary target semantics for auxiliary study classification."""

    class task_type:
        """Declare the task type of the auxiliary outcome forecast."""

        name = "BINARY_CLASSIFICATION"


def study_design(
    fore: SiteForecaster, ix: np.ndarray, ends: np.ndarray, sparse_nn: StudyNeighbors
) -> pd.DataFrame:
    """Build individual study attributes and censored program-neighbor histories."""
    ids = np.asarray(ix)
    X = fore.attr.iloc[ids].reset_index(drop=True)
    X["duration_years"] = (ends - fore.start[ids]) / DAY / 365
    hist = None
    sa = adverse_table(fore.db)
    for t in np.unique(ends):
        m = ends == t
        tmp = study_history(fore.db, fore.W, t, ids[m], fore.known, sa)
        if hist is None:
            hist = np.empty((len(ix), len(tmp.columns)), dtype="float32")
        hist[m] = tmp.to_numpy()
    return pd.concat(
        [
            X,
            pd.DataFrame(hist, columns=tmp.columns),
            sparse_nn.neighbor_features(ids, ends, "out"),
            sparse_nn.neighbor_features(ids, ends, "sa"),
        ],
        axis=1,
    )


def site_candidates(
    db: dict[str, pd.DataFrame],
    task: EntityTask,
    train: pd.DataFrame,
    cutoff: pd.Timestamp,
    seed: int = 0,
) -> dict[str, np.ndarray]:
    # All studies/sites in the censored database are scored before any query is
    # presented.
    """Forecast site outcomes using study hazards and program success estimates."""
    fore = SiteForecaster(db, seed)
    t = pd.Timestamp(cutoff).value // 10**9
    eligible = np.flatnonzero(fore.has_site & (fore.start <= t) & (fore.finish > t))
    past = np.flatnonzero(fore.has_site & (fore.report <= t))
    mature = train[train[task.time_col] + task.timedelta <= cutoff]
    stats = (
        mature.groupby(task.entity_col)[task.target_col]
        .agg(["sum", "count"])
        .reindex(np.arange(fore.W["facilities"].shape[1]), fill_value=0)
    )
    siteprior = (stats["sum"].to_numpy() + 2) / (stats["count"].to_numpy() + 5)
    models = fore.fit_models(t) if len(eligible) and len(past) else None
    if models is None or np.unique(fore.success[past]).size < 2:
        return {
            f"study_{label}_{beta}_{bias}": siteprior.astype("float32")
            for label in ("tfm", "siteweight", "blend")
            for beta in (0.65, 1.3)
            for bias in (-0.20, 0.0, 0.20)
        }
    haz, gb = models
    feat = fore.features(eligible, t)
    h = haz.predict_proba(feat)[:, 1].clip(0.00005, 0.95)
    prior = gb.predict_proba(feat)[:, 1].clip(0.005, 0.995)
    A = fore.W["facilities"][eligible].T.tocsr()
    W = fore.W["facilities"][past]
    y = fore.success[past]
    when = pd.DatetimeIndex((fore.report[past] - 1).astype("datetime64[s]"))
    origin = seconds(pd.to_datetime({"year": when.year, "month": 1, "day": 1}))
    origin = np.maximum(origin, fore.start[past])
    origin = np.minimum(origin, fore.report[past] - 1)
    # Year bins preserve the outcome cutoff while keeping dynamic neighborhood
    # computation tractable.
    year0 = seconds(pd.to_datetime({"year": when.year, "month": 1, "day": 1}))
    hist_anchor = np.minimum(year0, fore.report[past] - 1)
    nn = StudyNeighbors(db)
    xt = study_design(fore, past, hist_anchor, nn)
    xq = study_design(fore, eligible, np.full(len(eligible), t), nn)
    xt["duration_years"] = (origin - fore.start[past]) / DAY / 365
    docs = study_docs(db)
    ids = np.r_[past, eligible]
    vec = vectorize(docs, past, ids)
    svd = TruncatedSVD(n_components=48, n_iter=5, random_state=seed)
    z = svd.fit_transform(vec[: len(past)])
    zq = svd.transform(vec[len(past) :])
    txtkeys = [f"text_axis_{j}" for j in range(48)]
    xt = pd.concat([xt, pd.DataFrame(z, columns=txtkeys)], axis=1)
    xq = pd.concat([xq, pd.DataFrame(zq, columns=txtkeys)], axis=1)
    size = np.asarray(W.sum(axis=1)).ravel()
    rng = np.random.default_rng(seed)
    ix = np.r_[
        np.arange(len(past)),
        rng.choice(
            len(past),
            len(past),
            replace=True,
            p=(0.1 + np.sqrt(size)) / (0.1 + np.sqrt(size)).sum(),
        ),
    ]
    # Inputs to this second-stage predictor are study-level historical records, not site
    # task rows.
    p1 = pfn_predict(
        "rel-trial", "site-program", BinaryTask(), xt, y, xq, "pfnlarge", seed
    )
    p2 = pfn_predict(
        "rel-trial",
        "site-program",
        BinaryTask(),
        xt.iloc[ix],
        y[ix],
        xq,
        "pfnlarge",
        seed + 1,
    )
    result = {}
    for label, prob in [
        ("tfm", p1),
        ("siteweight", p2),
        ("blend", 0.35 * p1 + 0.4 * p2 + 0.25 * prior),
    ]:
        for beta in (0.65, 1.3):
            hh = (h**beta).clip(1e-8, 0.999)
            mu = np.asarray(A @ hh)
            den = 1 - np.exp(A @ np.log1p(-hh))
            none = 1 - den
            for bias in (-0.20, 0.0, 0.20):
                pp = expit(logit(prob.clip(0.002, 0.998)) + bias)
                pa = np.asarray(A @ (hh * pp)) / np.maximum(mu, 1e-9)
                allfail = (np.exp(A @ np.log1p(-hh * pp)) - none) / np.maximum(
                    den, 1e-9
                )
                allpass = (np.exp(A @ np.log1p(-hh * (1 - pp))) - none) / np.maximum(
                    den, 1e-9
                )
                med = np.where(allfail > 0.5, 0.0, np.where(allpass > 0.5, 1.0, pa))
                score = np.where(mu < 1e-8, siteprior, med)
                result[f"study_{label}_{beta}_{bias}"] = score.astype("float32")
    return result
