"""Validation-guided GraphReduce system."""

from relarena.models.kurversc.model import KURVERSC_DEFAULTS, KurveRSCSystem
from relarena.models.kurversc.optimized import KurveRSC20261221System
from relarena.models.kurversc.staged import KurveRSC20261022System

__all__ = [
    "KURVERSC_DEFAULTS",
    "KurveRSCSystem",
    "KurveRSC20261022System",
    "KurveRSC20261221System",
]
