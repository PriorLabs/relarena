"""PIT-4B with LoRA on attention and MLP projections."""

from __future__ import annotations

from types import MethodType, SimpleNamespace
from typing import TYPE_CHECKING, Any

from relarena.models.kronecker.decision import DecisionModel, Recipe
from relarena.models.kronecker.model import Kronecker2B, Trainer
from relarena.models.kronecker.pit_context import MODEL, REVISION, tokenizer

if TYPE_CHECKING:
    import torch

TARGET = r"transformer\.h\.\d+\.(attn\.(c_q|c_k|c_v|c_proj)|mlp\.(c_fc|c_proj))"


class PITDecision(DecisionModel):
    """PIT with tied input and output embeddings and 120 LoRA projections."""

    def __init__(self) -> None:
        """Load PIT and attach LoRA to each decoder block."""
        import torch
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModelForCausalLM

        self.tokenizer = tokenizer()
        self.pad_token = self.tokenizer.pad_token_id
        base = AutoModelForCausalLM.from_pretrained(
            MODEL,
            revision=REVISION,
            code_revision=REVISION,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            use_safetensors=True,
        )
        base.config.use_cache = False
        recipe = Recipe()
        config = LoraConfig(
            target_modules=TARGET,
            r=recipe.lora_rank,
            lora_alpha=recipe.lora_alpha,
            lora_dropout=recipe.lora_dropout,
        )
        self.model = get_peft_model(base, config).to("cuda")
        self.no_positions = torch.empty(0, dtype=torch.long, device="cuda")
        if sum(p.numel() for _, p in self.trainable()) != 47_185_920:
            raise ValueError("Unexpected PIT adapter dimensions")

    def inner(self, **kwargs) -> SimpleNamespace:
        """Return final hidden states with an empty vocabulary projection."""
        out = self.model(
            **kwargs,
            output_hidden_states=True,
            output_attentions=False,
            logits_to_keep=self.no_positions,
            return_dict=True,
        )
        return SimpleNamespace(last_hidden_state=out.hidden_states[-1])


def _compile_projections(decision: PITDecision) -> None:
    import torch
    from peft.tuners.lora.layer import Linear
    from torch._inductor import config
    from torch.nn import functional as F

    config.fallback_random = True
    torch._dynamo.config.recompile_limit = 128

    def adapter(
        result: torch.Tensor,
        x: torch.Tensor,
        a: torch.Tensor,
        b: torch.Tensor,
        scaling: float,
        p: float,
        training: bool,
    ) -> torch.Tensor:
        hidden = F.dropout(x.to(a.dtype), p, training)
        delta = F.linear(F.linear(hidden, a), b) * scaling
        return (result + delta).to(result.dtype)

    fused = torch.compile(adapter, dynamic=True, fullgraph=True)

    def forward(layer: Any, x: torch.Tensor, *args, **kwargs) -> torch.Tensor:
        if (
            args
            or kwargs
            or layer.disable_adapters
            or layer.merged
            or layer.active_adapters != ["default"]
        ):
            return Linear.forward(layer, x, *args, **kwargs)
        fn = adapter if torch.compiler.is_compiling() else fused
        return fn(
            layer.base_layer(x),
            x,
            layer.lora_A["default"].weight,
            layer.lora_B["default"].weight,
            layer.scaling["default"],
            layer.lora_dropout["default"].p,
            layer.training,
        )

    blocks = decision.model.get_base_model().transformer.h
    for layer in blocks.modules():
        if isinstance(layer, Linear):
            layer.forward = MethodType(forward, layer)
    for block in blocks:
        block.mlp.compile(fullgraph=True, dynamic=True)


class PITTrainer(Trainer):
    """Train PIT on right-padded batches."""

    compile_projections = True

    def __init__(self, letters: list[int], regression: bool = False) -> None:
        """Initialize the PIT readout and projection mode."""
        import torch

        torch.set_float32_matmul_precision("highest")
        self.torch = torch
        self.model = PITDecision()
        if self.compile_projections:
            _compile_projections(self.model)
        self.letters = letters
        self.keys = {}
        self.padded = None
        self.regression = regression
        self.head = self.knots = None
        self.hidden_size = self.model.model.get_input_embeddings().weight.shape[1]


class KroneckerPIT(Kronecker2B):
    """Kronecker with the December 2014 PIT checkpoint."""

    name = "kronecker-pit-4b"
    backbone = (MODEL, REVISION)
    trainer_class = PITTrainer


class _EagerTrainer(PITTrainer):
    compile_projections = False


class KroneckerPITEager(KroneckerPIT):
    """PIT with eager PEFT projections."""

    name = "kronecker-pit-4b-eager"
    trainer_class = _EagerTrainer
