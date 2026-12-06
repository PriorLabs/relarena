"""Resolve public weights and configure inductive TabPFN prediction."""

from __future__ import annotations

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np

if TYPE_CHECKING:
    from tabpfn import TabPFNClassifier, TabPFNRegressor


import os


def checkpoint(fast: bool = False) -> Path:
    """Resolve a revision-pinned model checkpoint in the local or Hub cache."""
    filename = "tabpfn-v3.5" + ("-fast" if fast else "") + "-20260909.safetensors"
    local = Path(os.environ.get("ARENA_MODEL_DIR", "weights")) / filename
    if local.is_file():
        return local
    from huggingface_hub import hf_hub_download

    return Path(
        hf_hub_download(
            repo_id="Prior-Labs/tabpfn_3_5",
            filename=filename,
            revision="06bf2ba35c80a92a3b9abb436b99cf49e7a0365e",
        )
    )


def inference_options() -> dict[str, bool | None]:
    """Disable transductive query grouping and row fingerprints."""
    return {
        "APPEND_GROUP_AGGREGATES": False,
        "POOL_GROUP_PREDICTIONS": None,
        "FINGERPRINT_FEATURE": False,
    }


def predict_blocks(
    model: TabPFNClassifier | TabPFNRegressor,
    values: np.ndarray,
    reference: np.ndarray,
    context_size: int,
    *,
    binary: bool = False,
    quantiles: list[float] | None = None,
    batch: int = 1024,
) -> np.ndarray:
    """Use a fixed tensor shape for every call, padding with a training row.

    This also keeps floating-point kernel selection independent of the number of
    queries. Each prediction attends only to the fitted context.
    """
    import numpy as np

    if context_size + batch > 1_000_000:
        raise ValueError(
            "TabPFN context plus prediction batch exceeds one million rows."
        )
    out = []
    for i in range(0, len(values), batch):
        part = values[i : i + batch]
        block = np.broadcast_to(reference, (batch, len(reference))).copy()
        block[: len(part)] = part
        if binary:
            p = model.predict_proba(block)
        elif quantiles is None:
            p = model.predict(block, output_type="median")
        else:
            p = np.stack(
                model.predict(block, output_type="quantiles", quantiles=quantiles),
                axis=1,
            )
        out.append(p[: len(part)])
    return np.concatenate(out)
