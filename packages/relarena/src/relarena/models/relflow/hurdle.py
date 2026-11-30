"""Fit a zero hurdle on the native V5 regression scale or the V4 positive bins."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import polars as pl
import relflow as rf

MAX_BINS = 32


@dataclass(frozen=True)
class Hurdle:
    """Frozen supervised head, with positive bin boundaries only for V4."""

    kind: str
    cuts: tuple[float, ...] | None = None
    amounts: tuple[float, ...] = ()

    @classmethod
    def fit(cls, values: np.ndarray, *, target_kind: str = "enum") -> Hurdle | None:
        """Select from fitting labels with both positives and at least 5% zeros."""
        if target_kind not in {"ordinal", "number", "enum"}:
            raise ValueError(f"Unsupported hurdle target kind {target_kind!r}.")
        if not np.isfinite(values).all():
            raise ValueError("Regression fitting labels must be finite.")
        zeros = np.count_nonzero(values == 0)
        if zeros == len(values) or zeros < 0.05 * len(values) or (values < 0).any():
            return None
        if target_kind != "enum":
            return cls(target_kind)
        positive = values[values > 0]
        positive.sort()
        unique = np.unique(positive)
        if len(unique) <= MAX_BINS:
            return cls("enum", tuple(unique[:-1].tolist()), tuple(unique.tolist()))
        # Keep repeated amounts in one bin and use observed lower medians.
        ranks = (np.arange(1, MAX_BINS) * len(positive) - 1) // MAX_BINS
        cuts = np.unique(positive[ranks])
        cuts = cuts[cuts < positive[-1]]
        stops = np.searchsorted(positive, cuts, side="right")
        bounds = np.r_[0, stops, len(positive)]
        amounts = positive[(bounds[:-1] + bounds[1:] - 1) // 2]
        return cls("enum", tuple(cuts.tolist()), tuple(amounts.tolist()))

    def field(self) -> dict:
        """Declare the masked target and the outputs needed by its readout."""
        if self.kind != "enum":
            return {"type": self.kind, "mask": True}
        return {
            "type": "enum",
            "values": list(range(len(self.amounts))),
            "topk": [max(2, len(self.amounts))],
            "mask": True,
        }

    def postprocessor(self, model: rf.Model) -> rf.Postprocessor:
        """Bind the zero decision and positive readout to this fitted head."""
        if self.kind == "enum":
            return mixture_median.partial(amounts=self.amounts)
        # Both numeric heads use weighted state cross-entropy. Undo the fitted
        # relative weight in the null odds before applying the threshold.
        weights = model.nodes["/target"].embedder.counter.weight
        odds_scale = (weights[rf.Tokens.valued] / weights[rf.Tokens.null]).item()
        # Project a nonpositive readout onto the positive support. Valid
        # continuous predictions can fall below the smallest observed label.
        minimum = 1.0 if self.kind == "ordinal" else float(np.nextafter(0.0, 1.0))
        return positive_estimate.partial(odds_scale=odds_scale, minimum=minimum)


@dataclass(frozen=True)
class Bins:
    """Distributional regression head: a categorical over quantile bins of labels.

    Bin ``i`` holds labels in ``(cuts[i-1], cuts[i]]`` and is represented by the lower
    median of its fitting labels. The readout is the lower median of the predicted
    distribution, which minimizes absolute error over the bin representatives. Zeros
    and other repeated labels keep one bin, so zero inflation needs no separate state.
    """

    cuts: tuple[float, ...]
    amounts: tuple[float, ...]
    kind = "bins"

    @classmethod
    def fit(cls, values: np.ndarray, n_bins: int) -> Bins:
        """Cut the fitting labels into at most ``n_bins`` bins at their quantiles."""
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
        """Declare a masked enum target that reads out every bin's probability."""
        return {
            "type": "enum",
            "values": list(range(len(self.amounts))),
            "topk": [len(self.amounts)],
            "mask": True,
        }

    def preprocessor(self) -> rf.Preprocessor:
        """Bind the label-to-bin-index mapping to these cuts."""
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
        """Return the bin representative at each row's lower median."""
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


@rf.preprocess
def positive_target(
    frame: pl.DataFrame, *, cuts: tuple[float, ...] | None
) -> pl.DataFrame:
    """Map target zeros to null and retain native positive values or their V4 bins."""
    values = frame["target"].to_numpy()
    if not np.isfinite(values).all() or (values < 0).any():
        raise ValueError("A hurdle target requires finite nonnegative labels.")
    positive = (
        pl.col("target")
        if cuts is None
        else pl.Series("target", np.searchsorted(cuts, values), dtype=pl.Int64)
    )
    return frame.with_columns(
        pl.when(pl.col("target") > 0).then(positive).otherwise(None).alias("target")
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


@rf.postprocess
def mixture_median(frame: pl.DataFrame, *, amounts: tuple[float, ...]) -> pl.DataFrame:
    """Return the lower median of the predicted zero-plus-positive distribution."""
    target = frame["predictions"].struct.field("target")
    zero, valued = state_mass(target)
    mass = zero + valued
    candidates = target.struct.field("content").struct.field("topk").explode()
    shape = (len(frame), len(amounts))
    ids = candidates.struct.field("value").cast(pl.Int64).to_numpy().reshape(shape)
    probabilities = candidates.struct.field("probability").to_numpy().reshape(shape)
    if not np.isfinite(probabilities).all():
        raise ValueError("The hurdle decoder returned nonfinite bin probabilities.")
    ordered = np.empty(shape, dtype=np.float64)
    np.put_along_axis(ordered, ids, probabilities, axis=1)
    cdf = zero[:, None] + valued[:, None] * np.cumsum(ordered, axis=1)
    index = np.minimum((cdf < mass[:, None] / 2).sum(axis=1), len(amounts) - 1)
    prediction = np.where(zero >= mass / 2, 0.0, np.asarray(amounts)[index])
    return frame.select("inputs").with_columns(
        pl.Series("estimate", prediction), pl.Series("p_zero", zero / mass)
    )
