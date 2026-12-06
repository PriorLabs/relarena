"""Low-variance forecasts from historic field strength and driver ordering."""

from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.special import expit


def race_priors(name: str, x: pd.DataFrame) -> dict[str, np.ndarray]:
    """Translate historical driver and team skill into monthly race outcomes."""
    age = x.age.fillna(28.0).to_numpy()
    raw = x.entity_id.to_numpy()
    seen = x.race_n0.to_numpy() > 0
    lag = x.freeze_lag.to_numpy() / 365.25
    # Consecutive ID assignments often form cohorts. Shrink the order feature for
    # distant IDs.
    score_id = 1 / (1 + raw / 20)
    out = {}
    rate = x.races_season.fillna(2).clip(1, 4).to_numpy()
    cols = {
        "driver-position": "finish",
        "driver-top3": "grid",
        "driver-dnf": "survival",
    }
    path = cols[name]
    for half in (1.5, 4.0, 10.0):

        def rating(comp: str, signal: str) -> np.ndarray:
            return x[f"skill_{comp}_{signal}_{half}"].fillna(0).to_numpy()

        for car in (0.25, 0.65):
            ability = rating("driver", path) + car * (
                rating("team", path) + rating("car", path) * np.exp(-lag / 4)
            )
            grid = rating("driver", "grid") + car * (
                rating("team", "grid") + rating("car", "grid") * np.exp(-lag / 4)
            )
            # Inexperienced drivers receive a field-level prior. A younger debut is
            # predictive of pace.
            ability = 0.65 * ability + 0.35 * grid
            ability += np.where(seen, 0, 0.012 * np.clip(26 - age, -12, 7) - 0.055)
            if name == "driver-position":
                pred = 11.2 - 15 * ability
            elif name == "driver-dnf":
                pred = 1 - np.power(expit(0.80 + 5.0 * ability), np.maximum(1, rate))
            else:
                pred = 1 - np.power(
                    1 - expit(-2.6 + 10.0 * ability), np.maximum(1, rate)
                )
            out[f"rating_{half}_{car}"] = pred
            for influence in (0.10, 0.30, 0.55):
                order = (score_id - 0.4) * influence
                value = ability + order
                if name == "driver-position":
                    p = 11.2 - 15 * value
                elif name == "driver-dnf":
                    p = 1 - np.power(expit(0.80 + 5 * value), rate)
                else:
                    p = 1 - np.power(1 - expit(-2.6 + 10 * value), rate)
                out[f"order_{half}_{car}_{influence}"] = p
    if name == "driver-position":
        out["idonly"] = 14 - 8 * score_id
    else:
        out["idonly"] = score_id if name == "driver-top3" else 1 - score_id
    return out
