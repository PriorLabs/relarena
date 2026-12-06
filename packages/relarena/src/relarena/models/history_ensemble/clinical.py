"""Estimate clinical outcomes and study-reporting hazards."""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

if TYPE_CHECKING:
    from lightgbm import LGBMClassifier


from scipy.sparse import coo_matrix

from .history import DAY, divide, integers, numbers, seconds, take
from .trials import known_results, study_attributes


def associations(db: dict[str, pd.DataFrame]) -> dict[str, csr_matrix]:
    """Build sparse study-to-site, intervention, condition and sponsor matrices."""
    n = len(db["studies"])
    out = {}
    for name, key in [
        ("facilities", "facility_id"),
        ("sponsors", "sponsor_id"),
        ("conditions", "condition_id"),
        ("interventions", "intervention_id"),
    ]:
        table = db[name + "_studies"]
        a = integers(table.nct_id)
        b = integers(table[key])
        m = (a >= 0) & (b >= 0)
        out[name] = (
            coo_matrix(
                (np.ones(m.sum(), dtype="float32"), (a[m], b[m])),
                shape=(n, len(db[name])),
            )
            .tocsr()
            .sign()
        )
    return out


def study_history(
    db: dict[str, pd.DataFrame],
    matrices: dict[str, csr_matrix],
    cutoff: int,
    studies: np.ndarray,
    outcomes: pd.DataFrame,
    adverse: pd.DataFrame,
) -> pd.DataFrame:
    """Pool previously published outcomes through each study's affiliations."""
    cols = {}
    oc = outcomes[outcomes.date <= pd.Timestamp(cutoff, unit="s")]
    sa = adverse[adverse.date <= pd.Timestamp(cutoff, unit="s")]
    inv = integers(oc.nct_id)
    sid = integers(sa.nct_id)
    en = np.maximum(take(numbers(db["studies"].enrollment), sid), 1)
    en = np.nan_to_num(en, nan=100)
    for group, W in matrices.items():
        query = W[studies]
        norm = np.maximum(np.asarray(query.sum(axis=1)).ravel(), 1.0)
        for ty, train_ids, values, prior in [
            ("trial_success", inv, numbers(oc.study_success), 0.65),
            ("primary_all", inv, numbers(oc.site_success), 0.40),
            ("saerate", sid, np.log1p(numbers(sa.subjects_affected) / en * 100), 1.0),
            ("saecount", sid, np.log1p(numbers(sa.subjects_affected)), 1.0),
        ]:
            wx = W[train_ids]
            cnt = np.asarray(wx.sum(axis=0)).ravel()
            total = np.asarray(wx.T @ values)
            mean = (total + 4 * prior) / (cnt + 4)
            den = np.asarray(query @ cnt)
            sumval = np.asarray(query @ total)
            cols[f"{group}_{ty}_pooled"] = (sumval + 4 * prior) / (den + 4)
            cols[f"{group}_{ty}_equal"] = (query @ mean) / norm
            cols[f"{group}_{ty}_count"] = np.log1p(den)
    return pd.DataFrame(cols).astype("float32")


def adverse_table(db: dict[str, pd.DataFrame]) -> pd.DataFrame:
    """Group eligible serious adverse events and deaths by reporting study."""
    a = db["reported_event_totals"]
    return (
        a[a.event_type.isin(["serious", "deaths"])]
        .groupby(["nct_id", "date"], as_index=False)
        .subjects_affected.sum()
    )


def graph_features(
    db: dict[str, pd.DataFrame], ids: np.ndarray, ends: np.ndarray
) -> pd.DataFrame:
    """Compute neighborhood outcomes at each supplied historical cutoff."""
    mats = associations(db)
    known = known_results(db)
    sa = adverse_table(db)
    out = None
    for t in np.unique(ends):
        mask = ends == t
        part = study_history(db, mats, t, ids[mask], known, sa)
        if out is None:
            out = np.empty((len(ids), len(part.columns)), dtype="float32")
        out[mask] = part.to_numpy()
    return pd.DataFrame(out, columns=part.columns)


class SiteForecaster:
    """Estimate the occurrence and outcome of a report at each clinical site."""

    def __init__(self, db: dict[str, pd.DataFrame], seed: int = 0) -> None:
        """Index study starts, outcome reports and site affiliations."""
        self.db = db
        self.attr = study_attributes(db)
        self.W = associations(db)
        self.known = known_results(db)
        n = len(self.attr)
        self.start = seconds(db["studies"].start_date)
        self.seed = seed
        self.report = np.full(n, 2**60, dtype="int64")
        self.success = np.zeros(n)
        idx = integers(self.known.nct_id)
        self.report[idx] = seconds(self.known.date)
        self.success[idx] = numbers(self.known.site_success)
        # A previous results record, including nonqualifying outcomes, signals that a
        # trial already ended.
        any_end = (
            pd.concat(
                [
                    db[name][["nct_id", "date"]]
                    for name in (
                        "outcomes",
                        "reported_event_totals",
                        "drop_withdrawals",
                        "outcome_analyses",
                    )
                ]
            )
            .groupby("nct_id")
            .date.min()
            .reindex(np.arange(n))
        )
        self.finish = np.where(any_end.isna(), 2**60, seconds(any_end))
        self.mat = self.attr.to_numpy(dtype="float32")
        self.n = n
        self.has_site = np.asarray(self.W["facilities"].sum(axis=1)).ravel() > 0

    def features(self, ids: np.ndarray, origin: int | np.ndarray) -> np.ndarray:
        """Build study age and prospective attributes at a given reporting origin."""
        ages = (origin - self.start[ids]) / DAY
        return np.column_stack(
            [
                self.mat[ids],
                ages,
                np.log1p(ages.clip(0)),
                np.full(len(ids), origin / (365.25 * DAY)),
            ]
        ).astype("float32")

    def fit_models(self, cutoff: int) -> tuple[LGBMClassifier, LGBMClassifier] | None:
        """Fit historical study-reporting hazards and primary-outcome probabilities."""
        from lightgbm import LGBMClassifier

        rng = np.random.default_rng(self.seed)
        X = []
        yb = []
        weights = []
        delta = 365 * DAY
        t = cutoff - delta
        while t >= self.start.min() and len(X) < 16:
            eligible = np.flatnonzero(
                self.has_site & (self.start <= t) & (self.finish > t)
            )
            positive = self.report[eligible] <= t + delta
            sel_pos = eligible[positive]
            sel_neg = eligible[~positive]
            n_neg = min(len(sel_neg), max(1200, len(sel_pos) * 10))
            neg = rng.choice(sel_neg, n_neg, replace=False)
            ids = np.r_[sel_pos, neg]
            if len(ids):
                X.append(self.features(ids, t))
                yb.append(np.r_[np.ones(len(sel_pos)), np.zeros(len(neg))])
                weights.append(
                    np.r_[
                        np.ones(len(sel_pos)),
                        np.full(len(neg), len(sel_neg) / max(1, n_neg)),
                    ]
                )
            t -= delta
            if t < cutoff - 18 * delta:
                break
        report_ids = np.flatnonzero((self.report <= cutoff) & self.has_site)
        if len(report_ids) < 70 or not X or sum(arr.sum() for arr in yb) < 40:
            return None

        def model(n: int, leaf: int) -> LGBMClassifier:
            return LGBMClassifier(
                n_estimators=n,
                learning_rate=0.045,
                num_leaves=leaf,
                min_child_samples=40,
                n_jobs=4,
                verbosity=-1,
                random_state=self.seed,
                colsample_bytree=0.8,
                reg_lambda=4,
            )

        hazard = model(300, 24)
        hazard.fit(
            np.vstack(X), np.concatenate(yb), sample_weight=np.concatenate(weights)
        )
        prob = model(260, 13)
        duration = np.maximum(
            self.start[report_ids], self.report[report_ids] - delta // 2
        )
        outcomes = self.success[report_ids]
        w = np.sqrt(
            np.minimum(
                100.0,
                1 + np.asarray(self.W["facilities"][report_ids].sum(axis=1)).ravel(),
            )
        )
        prob.fit(
            self.features(report_ids, duration), outcomes, sample_weight=w / np.mean(w)
        )
        return hazard, prob

    def predict_sites(self, cutoff: int) -> dict[str, np.ndarray]:
        """Combine probabilities across active studies at every site in the database."""
        active = np.flatnonzero(
            self.has_site & (self.start <= cutoff) & (self.finish > cutoff)
        )
        A = self.W["facilities"][active].T.tocsr()
        models = self.fit_models(cutoff)
        x = self.features(active, cutoff)
        if models is None:
            hh = np.full(len(active), 0.014)
            prob = np.full(len(active), 0.42)
        else:
            hh = models[0].predict_proba(x)[:, 1].clip(0.00005, 0.95)
            prob = models[1].predict_proba(x)[:, 1].clip(0.005, 0.995)
        count = np.asarray(A.sum(axis=1)).ravel()
        out = {"hazard_count": count}

        def norm(a: np.ndarray, b: np.ndarray) -> np.ndarray:
            return divide(a, b)

        for beta in (0.65, 1.0, 1.5):
            h = np.clip(hh**beta, 1e-8, 0.999)
            mu = np.asarray(A @ h)
            lam = np.asarray(A @ (h * prob))
            mean = norm(lam, mu)
            none = np.exp(A @ np.log1p(-h))
            den = np.maximum(1 - none, 1e-9)
            allfail = (np.exp(A @ np.log1p(-h * prob)) - none) / den
            allpass = (np.exp(A @ np.log1p(-h * (1 - prob))) - none) / den
            median = np.where(allfail >= 0.5, 0, np.where(allpass >= 0.5, 1, mean))
            for k, arr in [
                ("mu", mu),
                ("p", mean),
                ("allfail", allfail),
                ("allpass", allpass),
                ("median", median),
                ("n_eff", norm(mu**2, A @ (h * h))),
                ("riskvar", norm(A @ (h * prob**2), mu) - mean**2),
            ]:
                out[f"haz_{k}_{beta}"] = arr
        # A center's recent neighbors are other sites treating the same active study
        # populations.
        complete = integers(
            self.known.loc[self.known.date <= pd.Timestamp(cutoff, unit="s"), "nct_id"]
        )
        B = self.W["facilities"][complete].T.tocsr()
        hist_success = (B @ self.success[complete] + 2.0) / (
            np.asarray(B.sum(axis=1)).ravel() + 5.0
        )
        study_peers = (A.T @ hist_success) / np.maximum(
            np.asarray(A.sum(axis=0)).ravel(), 1
        )
        out["site_peer_p"] = norm(A @ (hh * study_peers), A @ hh)
        out["study_max_h"] = np.asarray(A.multiply(hh).max(axis=1).toarray()).ravel()
        return pd.DataFrame(out).astype("float32")


def site_scores(
    db: dict[str, pd.DataFrame], ids: np.ndarray, ends: np.ndarray, seed: int
) -> pd.DataFrame:
    """Look up the site reporting forecast at each prediction origin."""
    forecaster = SiteForecaster(db, seed)
    out = None
    for t in np.unique(ends):
        sel = ends == t
        tab = forecaster.predict_sites(t)
        part = tab.iloc[ids[sel]].to_numpy()
        if out is None:
            out = np.empty((len(ids), part.shape[1]), dtype="float32")
        out[sel] = part
    return pd.DataFrame(out, columns=tab.columns)
