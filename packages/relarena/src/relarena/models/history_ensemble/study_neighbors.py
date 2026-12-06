"""Nearest historical trial programs in text and site/intervention incidence space."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.sparse import hstack
from sklearn.preprocessing import normalize

from .clinical import adverse_table, associations, known_results
from .history import DAY, integers, numbers, seconds


class StudyNeighbors:
    """Find related historical studies by sites, sponsors and interventions."""

    def __init__(self, db: dict[str, pd.DataFrame]) -> None:
        """Build study similarities and index the available historical outcomes."""
        self.db = db
        self.matrices = associations(db)
        s = db["studies"]
        n = len(s)
        views = []
        for k, wt in [
            ("facilities", 1.25),
            ("interventions", 1.2),
            ("conditions", 1.0),
            ("sponsors", 1.0),
        ]:
            X = self.matrices[k]
            idf = np.log1p(n / (1 + np.asarray(X.sum(axis=0)).ravel())).clip(1, 8)
            views.append(normalize(X.multiply(idf)) * wt)
        self.graph = normalize(hstack(views, format="csr"), copy=False)
        self.s = s
        self.out = known_results(db)
        self.sa = adverse_table(db)
        self.sdate = seconds(s.start_date)
        self.ens = numbers(s.enrollment)

    def neighbor_features(
        self, ids: np.ndarray, ends: np.ndarray, bank: str
    ) -> pd.DataFrame:
        """Summarize outcomes among the most similar completed studies."""
        result = None
        for t in np.unique(ends):
            sel = ends == t
            idx = ids[sel]
            tab = self.out if bank == "out" else self.sa
            historical = tab.loc[seconds(tab.date) <= t]
            past = integers(historical.nct_id)
            when = seconds(historical.date)
            if bank == "out":
                ys = np.stack(
                    [
                        numbers(historical.study_success),
                        numbers(historical.site_success),
                        np.log1p(numbers(historical.n_analysis)),
                    ],
                    axis=1,
                )
            else:
                count = numbers(historical.subjects_affected)
                en = np.maximum(np.nan_to_num(self.ens[past], nan=100), 1)
                ys = np.stack(
                    [
                        np.log1p(count),
                        np.log1p(count / en * 1000),
                        np.log1p(count / np.sqrt(en)),
                    ],
                    axis=1,
                )
            if result is None:
                result = np.full((len(ids), 15), np.nan, dtype="float32")
            if len(past) < 4:
                continue
            H = self.graph[past]
            out = np.full((len(idx), 15), np.nan)
            hage = np.maximum((when - self.sdate[past]) / DAY, 0)
            for i in range(0, len(idx), 224):
                q = idx[i : i + 224]
                sim = (self.graph[q] @ H.T).toarray()
                near = np.argpartition(sim, -min(24, len(past)), axis=1)[
                    :, -min(24, len(past)) :
                ]
                scores = np.take_along_axis(sim, near, axis=1)
                order = np.argsort(scores, axis=1)[:, ::-1]
                near = np.take_along_axis(near, order, axis=1)
                scores = np.take_along_axis(scores, order, axis=1)
                w = np.exp((scores - scores[:, :1]) * 12)
                w = w / w.sum(axis=1, keepdims=True)
                vals = ys[near]
                avg = (w[:, :, None] * vals).sum(axis=1)
                each = np.column_stack(
                    [
                        avg,
                        vals[:, 0, :],
                        vals[:, :3].mean(axis=1),
                        vals[:, :8].mean(axis=1),
                        scores[:, 0],
                        np.sum(w * hage[near], axis=1),
                        np.sum(w * when[near], axis=1) / DAY,
                    ]
                )
                out[i : i + len(q)] = each
            result[sel] = out
        return pd.DataFrame(result, columns=[f"program_{bank}_{j}" for j in range(15)])


def study_graph_extras(
    db: dict[str, pd.DataFrame], ids: np.ndarray, ends: np.ndarray
) -> pd.DataFrame:
    """Combine nearest-study success and adverse-event experience."""
    nn = StudyNeighbors(db)
    return pd.concat(
        [nn.neighbor_features(ids, ends, k) for k in ("out", "sa")], axis=1
    )
