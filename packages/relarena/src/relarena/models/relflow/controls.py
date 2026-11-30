"""Per-update cosine LR and pre-clip norm telemetry for a single-device full refit."""

from __future__ import annotations

import math
from collections.abc import Callable
from typing import TYPE_CHECKING, Any

import lightning.pytorch as lit
import torch

if TYPE_CHECKING:
    import relflow as rf


def multiplier(step: int, steps: int, floor: float) -> float:
    """Cosine LR factor from 1.0 at step 0 down to ``floor`` at step ``steps - 1``."""
    if steps <= 1 or step <= 0 or floor == 1.0:
        return 1.0
    if step >= steps - 1:
        return floor
    return floor + (1.0 - floor) * (1.0 + math.cos(math.pi * step / (steps - 1))) / 2


def scheduler(
    steps: int, floor: float
) -> Callable[[rf.Model, torch.optim.Optimizer], dict[str, Any]] | None:
    """Per-step cosine LambdaLR factory over ``steps``, or None for a constant LR."""
    if floor == 1.0:
        return None

    def bind(model: rf.Model, optimizer: torch.optim.Optimizer) -> dict[str, Any]:
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: multiplier(step, steps, floor)
        )
        return {"scheduler": schedule, "interval": "step", "frequency": 1}

    return bind


class OptimizerMeasurements(lit.Callback):
    """Observe actual optimizer LRs and unscaled gradients before they are clipped."""

    def __init__(self, steps: int, peak: float, floor: float, threshold: float):
        """Store the schedule horizon, peak LR, LR floor ratio and clip threshold."""
        # steps is the schedule horizon; training may stop earlier.
        self.steps = steps
        self.peak = peak
        self.floor = floor
        self.threshold = threshold
        self.updates = 0
        self.counts = None
        self.first_lr = None
        self.last_lr = None

    @torch.no_grad()
    def on_before_optimizer_step(
        self,
        trainer: lit.Trainer,
        pl_module: lit.LightningModule,
        optimizer: torch.optim.Optimizer,
    ) -> None:
        """Check clipping and the scheduled LR, then tally the pre-clip L2 norm."""
        if (
            trainer.gradient_clip_val != self.threshold
            or getattr(
                trainer.gradient_clip_algorithm,
                "value",
                trainer.gradient_clip_algorithm,
            )
            != "norm"
        ):
            raise ValueError(
                "Trainer clipping differs from the sampled L2 norm threshold"
            )
        rates = {float(group["lr"]) for group in optimizer.param_groups}
        # The completed step count, not this callback's tally: a resumed fit repeats
        # steps.
        expected = self.peak * multiplier(trainer.global_step, self.steps, self.floor)
        if len(rates) != 1:
            raise ValueError(
                "The shared recipe requires one learning rate across AdamW "
                "parameter groups"
            )
        rate = rates.pop()
        if not math.isclose(rate, expected, rel_tol=1e-12, abs_tol=1e-16):
            raise ValueError(
                f"Optimizer LR at step {trainer.global_step} is {rate}, "
                f"expected {expected}"
            )
        grads = [
            p.grad
            for group in optimizer.param_groups
            for p in group["params"]
            if p.grad is not None
        ]
        if not grads:
            raise ValueError("Optimizer update has no gradients")
        norm = torch.nn.utils.get_total_norm(grads, norm_type=2.0)
        if self.counts is None:
            self.counts = torch.zeros(3, device=norm.device, dtype=torch.int64)
            self.first_lr = rate
        self.counts.add_(
            torch.stack((norm > self.threshold, norm > 0.25, ~torch.isfinite(norm)))
        )
        self.last_lr = rate
        self.updates += 1

    def result(self, steps: int) -> dict[str, Any]:
        """Summary of a fit that completed ``steps`` optimizer steps."""
        if self.counts is None or steps < 1:
            raise ValueError(
                f"Observed {self.updates} optimizer updates for a fit of {steps} steps"
            )
        exceed, baseline, invalid = self.counts.tolist()
        if invalid:
            raise ValueError(
                f"Encountered {invalid} non-finite pre-clip gradient norms"
            )
        return {
            "optimizer_steps": steps,
            "executed_updates": self.updates,
            "gradient_clip_val": self.threshold,
            "gradient_clip_algorithm": "norm",
            "steps_above_clip": exceed,
            "fraction_above_clip": exceed / self.updates,
            "steps_above_0_25": baseline,
            "fraction_above_0_25": baseline / self.updates,
            "lr_floor_ratio": self.floor,
            "first_lr": self.first_lr,
            "last_lr": self.last_lr,
            "lr_measurement": "actual optimizer parameter groups before every update",
        }
