"""Regression heads: a zero hurdle for zero-inflated targets, a binned distribution."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import relflow as rf


@dataclass(frozen=True)
class Hurdle:
    """Frozen zero hurdle on the native ordinal or number regression scale."""

    kind: str

    @classmethod
    def fit(cls, values: np.ndarray, *, target_kind: str) -> Hurdle | None:
        """Select from fitting labels with both positives and at least 5% zeros."""
        if target_kind not in {"ordinal", "number"}:
            raise ValueError(f"Unsupported hurdle target kind {target_kind!r}.")
        if not np.isfinite(values).all():
            raise ValueError("Regression fitting labels must be finite.")
        zeros = np.count_nonzero(values == 0)
        if zeros == len(values) or zeros < 0.05 * len(values) or (values < 0).any():
            return None
        return cls(target_kind)

    def field(self) -> dict:
        """Declare the masked target."""
        return {"type": self.kind, "mask": True}

    def postprocessor(self, model: rf.Model) -> rf.Postprocessor:
        """Bind the zero decision and positive readout to this fitted head."""
        # Both numeric heads use weighted state cross-entropy. Undo the fitted
        # relative weight in the null odds before applying the threshold.
        weights = model.nodes["/target"].embedder.counter.weight
        odds_scale = (weights[rf.Tokens.valued] / weights[rf.Tokens.null]).item()
        # Project a nonpositive readout onto the positive support. Valid
        # continuous predictions can fall below the smallest observed label.
        minimum = 1.0 if self.kind == "ordinal" else float(np.nextafter(0.0, 1.0))
        return positive_estimate.partial(odds_scale=odds_scale, minimum=minimum)


@rf.preprocess
def positive_target(frame: pl.DataFrame) -> pl.DataFrame:
    """Map target zeros to null and keep the native positive values."""
    values = frame["target"].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("A hurdle target requires finite nonnegative labels.")
    return frame.with_columns(
        pl.when(pl.col("target") > 0)
        .then(pl.col("target"))
        .otherwise(None)
        .alias("target")
    )


def state_mass(
    target: pl.Series, odds_scale: float = 1.0
) -> tuple[np.ndarray, np.ndarray]:
    """Extract the two admissible states and undo any relative null weighting."""
    state = target.struct.field("state")
    zero = state.struct.field("null").to_numpy().astype(np.float64) * odds_scale
    valued = state.struct.field("valued").to_numpy().astype(np.float64)
    mass = zero + valued
    if (
        not np.isfinite(mass).all()
        or (mass <= 0).any()
        or (zero < 0).any()
        or (valued < 0).any()
    ):
        raise ValueError(
            "The hurdle decoder must assign finite mass to zero or a positive amount."
        )
    return zero, valued


@rf.postprocess
def positive_estimate(
    frame: pl.DataFrame, *, odds_scale: float, minimum: float
) -> pl.DataFrame:
    """Use zero for a null decision and the native positive estimate otherwise."""
    target = frame["predictions"].struct.field("target")
    zero, valued = state_mass(target, odds_scale)
    p_zero = zero / (zero + valued)
    amounts = target.struct.field("content").to_numpy().astype(np.float64, copy=False)
    if not np.isfinite(amounts).all():
        raise ValueError("The numeric hurdle returned a nonfinite amount.")
    prediction = np.where(p_zero >= 0.5, 0.0, np.maximum(minimum, amounts))
    return frame.select("inputs").with_columns(
        pl.Series("estimate", prediction), pl.Series("p_zero", p_zero)
    )


@dataclass(frozen=True)
class Bins:
    """Distributional regression head over quantile bins of the fitting labels.

    Bin ``i`` holds labels in ``(cuts[i-1], cuts[i]]`` and is represented by the
    lower median of its fitting labels. The readout is the lower median of the
    predicted distribution, which minimizes absolute error over the bin
    representatives. Zeros and other repeated labels keep one bin, so zero
    inflation needs no separate state.
    """

    cuts: tuple[float, ...]
    amounts: tuple[float, ...]

    @classmethod
    def fit(cls, values: np.ndarray, n_bins: int) -> Bins:
        """Cut the sorted fitting labels into at most ``n_bins`` quantile bins."""
        if type(n_bins) is not int or n_bins < 2:
            raise ValueError(f"Bins head needs an integer n_bins >= 2, got {n_bins!r}.")
        values = np.sort(np.asarray(values, dtype=np.float64))
        if not len(values) or not np.isfinite(values).all():
            raise ValueError("Bins head requires finite fitting labels.")
        unique = np.unique(values)
        if len(unique) <= n_bins:
            return cls(tuple(unique[:-1].tolist()), tuple(unique.tolist()))
        ranks = (np.arange(1, n_bins) * len(values) - 1) // n_bins
        cuts = np.unique(values[ranks])
        cuts = cuts[cuts < values[-1]]
        stops = np.searchsorted(values, cuts, side="right")
        bounds = np.r_[0, stops, len(values)]
        amounts = values[(bounds[:-1] + bounds[1:] - 1) // 2]
        return cls(tuple(cuts.tolist()), tuple(amounts.tolist()))

    def field(self) -> dict:
        """Declare the masked categorical target over bin indices."""
        return {
            "type": "enum",
            "values": list(range(len(self.amounts))),
            "topk": [len(self.amounts)],
            "mask": True,
        }

    def preprocessor(self) -> rf.Preprocessor:
        """Map fitting labels to bin indices."""
        return binned_target.partial(cuts=self.cuts)

    def probabilities(self, output: pl.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Row positions and the normalized bin distribution of every prediction."""
        target = output["predictions"].struct.field("target")
        candidates = target.struct.field("content").struct.field("topk").explode()
        shape = (len(output), len(self.amounts))
        ids = candidates.struct.field("value").cast(pl.Int64).to_numpy().reshape(shape)
        mass = (
            candidates.struct.field("probability")
            .to_numpy()
            .astype(np.float64)
            .reshape(shape)
        )
        if not np.isfinite(mass).all() or (mass < 0).any():
            raise ValueError("The bins decoder returned invalid probabilities.")
        ordered = np.empty(shape, dtype=np.float64)
        np.put_along_axis(ordered, ids, mass, axis=1)
        total = ordered.sum(axis=1, keepdims=True)
        if (total <= 0).any():
            raise ValueError("The bins decoder assigned no mass to any bin.")
        positions = output["inputs"].struct.field("__row_position").to_numpy()
        return positions, ordered / total

    def median(self, probabilities: np.ndarray) -> np.ndarray:
        """Lower median of each row's distribution over the bin representatives."""
        cdf = np.cumsum(probabilities, axis=1)
        index = np.minimum((cdf < 0.5).sum(axis=1), len(self.amounts) - 1)
        return np.asarray(self.amounts, dtype=np.float64)[index]


@rf.preprocess
def binned_target(frame: pl.DataFrame, *, cuts: tuple[float, ...]) -> pl.DataFrame:
    """Replace each finite fitting label with its bin index."""
    values = frame["target"].to_numpy().astype(np.float64)
    if not np.isfinite(values).all():
        raise ValueError("A bins target requires finite labels.")
    return frame.with_columns(
        pl.Series("target", np.searchsorted(np.asarray(cuts), values), dtype=pl.Int64)
    )
