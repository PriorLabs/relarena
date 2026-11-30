"""Per-update cosine LR and pre-clip norm telemetry for a single-device full refit."""

import math

import lightning.pytorch as lit
import torch


def multiplier(step, steps, floor):
    if steps <= 1 or step <= 0 or floor == 1.0:
        return 1.0
    if step >= steps - 1:
        return floor
    return floor + (1.0 - floor) * (1.0 + math.cos(math.pi * step / (steps - 1))) / 2


def scheduler(steps, floor):
    if floor == 1.0:
        return None

    def bind(model, optimizer):
        schedule = torch.optim.lr_scheduler.LambdaLR(
            optimizer, lr_lambda=lambda step: multiplier(step, steps, floor)
        )
        return {"scheduler": schedule, "interval": "step", "frequency": 1}

    return bind


class OptimizerMeasurements(lit.Callback):
    """Observe actual optimizer LRs and unscaled gradients before Lightning clips them."""

    def __init__(self, steps, peak, floor, threshold):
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
    def on_before_optimizer_step(self, trainer, pl_module, optimizer):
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
        # The completed step count, not this callback's tally: a resumed fit repeats steps.
        expected = self.peak * multiplier(trainer.global_step, self.steps, self.floor)
        if len(rates) != 1:
            raise ValueError(
                "The shared recipe requires one learning rate across AdamW parameter groups"
            )
        rate = rates.pop()
        if not math.isclose(rate, expected, rel_tol=1e-12, abs_tol=1e-16):
            raise ValueError(
                f"Optimizer LR at step {trainer.global_step} is {rate}, expected {expected}"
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

    def result(self, steps):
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
