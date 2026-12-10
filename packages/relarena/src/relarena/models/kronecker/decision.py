"""Qwen3.5-2B with a LoRA reset per seed: the decision model `model.Trainer` trains.

`model.Trainer` builds `DecisionModel(Recipe(), "cuda")` and trains its LoRA'd model
(`inner`, `model`, `pad_token`, `reset`, `trainable`) under its own loop and prompts.
"""

from __future__ import annotations

import logging
import time
from dataclasses import dataclass
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    import torch

MODEL = "Qwen/Qwen3.5-2B"
REVISION = "15852e8c16360a2fea060d615a32b45270f8a8fc"
# transformers' warning that a layer runs its reference PyTorch code, not a fast
# kernel; on a GPU it is an error.
FALLBACK = "falling back to its reference PyTorch implementation"


@dataclass(frozen=True)
class Recipe:
    """The LoRA adapters' settings."""

    lora_rank: int = 32
    lora_alpha: int = 64
    lora_dropout: float = 0.1


class NoFallback(logging.Filter):
    """Raise on transformers' fallback to reference PyTorch code."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Raise if `record` reports a fallback; pass every other record."""
        if FALLBACK in record.getMessage():
            raise RuntimeError(
                f"Kronecker-2B runs only on its fast kernels: {record.getMessage()}"
            )
        return True


def fla_causal_conv1d(
    hidden_states: torch.Tensor,
    weight: torch.Tensor,
    bias: torch.Tensor | None = None,
    activation: str | None = None,
    **kwargs,
) -> torch.Tensor:
    """Transformers' `causal_conv1d_fn` on flash-linear-attention's Triton kernel.

    (batch, channels, time) in and out. causal-conv1d, its fast path, has no wheel for
    this torch.
    """
    from fla.modules.causal_conv1d import causal_conv1d

    out, _ = causal_conv1d(
        hidden_states.transpose(1, 2),
        weight=weight,
        bias=bias,
        activation=activation,
        cu_seqlens=kwargs.get("cu_seqlens"),
    )
    return out.transpose(1, 2)


def use_fast_kernels() -> None:
    """Run Qwen3.5's short convolutions on fla's kernel; make any fallback an error."""
    from transformers.models.qwen3_5 import modeling_qwen3_5

    modeling_qwen3_5.causal_conv1d_fn = fla_causal_conv1d
    hub_kernels = logging.getLogger("transformers.integrations.hub_kernels")
    # So a quieter transformers verbosity can't skip the filter.
    hub_kernels.setLevel(logging.WARNING)
    if not any(isinstance(f, NoFallback) for f in hub_kernels.filters):
        hub_kernels.addFilter(NoFallback())


class DecisionModel:
    """Qwen3.5-2B with LoRA on every language-model linear, reset per seed."""

    def __init__(self, recipe: Recipe, device: str, verbose: bool = True) -> None:
        """Load the model and its LoRA adapters on `device`, and compile the kernels."""
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForImageTextToText, AutoProcessor

        self.device = device
        self.verbose = verbose
        if torch.device(device).type == "cuda":
            use_fast_kernels()
        self.tokenizer = AutoProcessor.from_pretrained(
            MODEL, revision=REVISION
        ).tokenizer
        # use_kernels=False: the gated delta nets run on the locked
        # flash-linear-attention, not on kernels fetched unpinned from the Hub.
        base = AutoModelForImageTextToText.from_pretrained(
            MODEL,
            revision=REVISION,
            dtype=torch.bfloat16,
            attn_implementation="sdpa",
            use_kernels=False,
        )
        linear = sorted(
            {
                name.rsplit(".", 1)[-1]
                for name, module in base.model.language_model.named_modules()
                if isinstance(module, torch.nn.Linear)
            }
        )
        config = LoraConfig(
            r=recipe.lora_rank,
            lora_alpha=recipe.lora_alpha,
            lora_dropout=recipe.lora_dropout,
            target_modules=rf".*language_model\.layers\.\d+\..*\.({'|'.join(linear)})",
        )
        self.model = get_peft_model(base, config).to(device)
        self.inner = self.model.base_model.model.model
        self.pad_token = self.tokenizer.pad_token_id
        if torch.device(device).type == "cuda":
            seconds = self.warm_up()
            self.log(
                f"🔧 kernels compiled in {seconds:.0f}s"
                " (one short prompt, forward and backward)"
            )

    def warm_up(self) -> float:
        """Seconds for one short prompt's forward and backward.

        That compiles the Triton kernels, and raises if a layer falls back to reference
        PyTorch code.
        """
        import torch

        start = time.time()
        ids = torch.tensor([self.tokenizer("warm up")["input_ids"]], device=self.device)
        self.model.train()
        self.inner(input_ids=ids).last_hidden_state.float().sum().backward()
        self.model.zero_grad(set_to_none=True)
        torch.cuda.synchronize()
        return time.time() - start

    def log(self, message: str) -> None:
        """Print `message` when verbose."""
        if self.verbose:
            print(message, flush=True)

    def reset(self, seed: int) -> None:
        """Re-initialize every LoRA adapter from `seed`."""
        import torch
        from peft.tuners.lora import LoraLayer

        torch.manual_seed(seed)
        for module in self.model.modules():
            if isinstance(module, LoraLayer):
                module.reset_lora_parameters("default", init_lora_weights=True)

    def trainable(self) -> list:
        """The (name, parameter) pairs that train: the LoRA adapters."""
        return [
            (name, p) for name, p in self.model.named_parameters() if p.requires_grad
        ]
