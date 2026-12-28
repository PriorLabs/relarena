"""Validation-guided GraphReduce system."""

from relarena.models.kurversc.model import KURVERSC_DEFAULTS, KurveRSCSystem
from relarena.models.kurversc.optimized import (
    KurveRSC20261226System,
    system_with_learner,
)
from relarena.models.kurversc.staged import KurveRSC20261022System
from relarena_core.registry import registry

registry.register_alias("kurversc-latest", KurveRSC20261226System.name)

__all__ = [
    "KURVERSC_DEFAULTS",
    "KurveRSCSystem",
    "system_with_learner",
    "KurveRSC20261022System",
    "KurveRSC20261226System",
]
