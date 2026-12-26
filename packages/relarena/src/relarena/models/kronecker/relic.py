"""Relic-Y2K-20B with packed attention and LoRA on decoder projections."""

from __future__ import annotations

import json
import math
from collections.abc import Iterable, Iterator
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from relarena.models.kronecker.model import Kronecker2B, Split, Trainer

MODEL = "GeneralReasoning/Relic-Y2K-20B-Chat"
REVISION = "1a4170aab71bb16ebc1455c1d95ab3f3d8293e44"


def packed_batches(
    rows: Iterable[int], lengths: np.ndarray, tokens: int
) -> Iterator[list[int]]:
    """Group rows by total unpadded length, longest first."""
    batch, used = [], 0
    for i in sorted(rows, key=lambda i: -lengths[i]):
        if batch and used + lengths[i] > tokens:
            yield batch
            batch, used = [], 0
        batch.append(i)
        used += lengths[i]
    if batch:
        yield batch


class _Adapter(nn.Module):
    def __init__(self, linear: nn.Linear) -> None:
        super().__init__()
        self.base = linear
        self.a = nn.Parameter(
            linear.weight.new_empty(32, linear.in_features, dtype=torch.float32)
        )
        self.b = nn.Parameter(
            linear.weight.new_empty(linear.out_features, 32, dtype=torch.float32)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Add the rank-32 update in the activation dtype."""
        down = F.linear(F.dropout(x, 0.1, self.training), self.a.to(x.dtype))
        return self.base(x) + 2 * F.linear(down, self.b.to(x.dtype))


def _load_model() -> nn.Module:
    from huggingface_hub import snapshot_download
    from safetensors.torch import load_file
    from transformers import Qwen3Config
    from transformers.dynamic_module_utils import get_class_from_dynamic_module

    root = Path(
        snapshot_download(
            MODEL,
            revision=REVISION,
            allow_patterns=[
                "config.json",
                "modeling_relic.py",
                "model*.safetensors",
                "model.safetensors.index.json",
            ],
        )
    )
    cls = get_class_from_dynamic_module(
        "modeling_relic.RelicForCausalLM",
        MODEL,
        revision=REVISION,
        code_revision=REVISION,
    )
    config = Qwen3Config.from_dict(json.loads((root / "config.json").read_text()))
    config.use_cache = False
    with torch.device("meta"):
        model = cls(config)
    index = json.loads((root / "model.safetensors.index.json").read_text())
    state = {}
    for shard in sorted(set(index["weight_map"].values())):
        tensors = load_file(str(root / shard), device="cuda:0")
        state.update({k: t.bfloat16() for k, t in tensors.items()})
    model.load_state_dict(state, strict=True, assign=True)
    return model.requires_grad_(False)


def _rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-second, first), dim=-1) * sin


class RelicDecision:
    """Relic with alternating local and global rotary embeddings."""

    def __init__(self) -> None:
        """Attach adapters to the frozen Relic decoder."""
        self.model = _load_model()
        self.inner = self.model.model
        self.adapters = []
        for path, layer in list(self.inner.layers.named_modules()):
            if isinstance(layer, nn.Linear):
                adapter = _Adapter(layer)
                self.inner.layers.set_submodule(path, adapter)
                self.adapters.append(adapter)
        if len(self.adapters) != 350:
            raise ValueError("Unexpected Relic decoder projections")

    @torch.no_grad()
    def reset(self, seed: int) -> None:
        """Reinitialize the adapters for one fit."""
        torch.manual_seed(seed)
        for mod in self.adapters:
            nn.init.kaiming_uniform_(mod.a, a=math.sqrt(5))
            mod.b.zero_()

    def trainable(self) -> list[tuple[str, nn.Parameter]]:
        """Return trainable LoRA parameters in decoder order."""
        return [(n, p) for n, p in self.model.named_parameters() if p.requires_grad]

    def last(self, ids: torch.Tensor, lengths: np.ndarray) -> torch.Tensor:
        """Return one normalized final token per packed sequence."""
        from torch.nn.attention import SDPBackend, sdpa_kernel
        from torch.nn.attention.varlen import varlen_attn
        from torch.utils.checkpoint import checkpoint

        cu = torch.as_tensor(
            np.cumsum([0, *lengths]), device=ids.device, dtype=torch.int32
        )
        pos = torch.as_tensor(
            np.concatenate([np.arange(n) for n in lengths]), device=ids.device
        )[None, :]
        peak = int(max(lengths))
        x = self.inner.embed_tokens(ids)
        rope = [
            tuple(t[0, :, None, :] for t in fn(pos, x.dtype))
            for fn in (self.inner.rotary_global, self.inner.rotary_local)
        ]
        cfg = self.inner.config

        def segment(h: torch.Tensor, start: int, end: int) -> torch.Tensor:
            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                for i in range(start, end):
                    layer = self.inner.layers[i]
                    attn = layer.self_attn
                    normalized = layer.input_layernorm(h)
                    q = attn.q_norm(
                        attn.q_proj(normalized).view(
                            -1, cfg.num_attention_heads, cfg.head_dim
                        )
                    )
                    k = attn.k_norm(
                        attn.k_proj(normalized).view(
                            -1, cfg.num_key_value_heads, cfg.head_dim
                        )
                    )
                    v = attn.v_proj(normalized).view_as(k)
                    cos, sin = rope[int(layer.sliding)]
                    out = varlen_attn(
                        _rotate(q, cos, sin),
                        _rotate(k, cos, sin),
                        v,
                        cu,
                        cu,
                        peak,
                        peak,
                        window_size=(
                            cfg.sliding_window - 1 if layer.sliding else -1,
                            0,
                        ),
                        enable_gqa=True,
                    )
                    h = h + attn.o_proj(out.flatten(1))
                    h = h + layer.mlp(layer.post_attention_layernorm(h))
            return h

        depth = len(self.inner.layers)
        if torch.is_grad_enabled() and ids.numel() > 2304:
            x.requires_grad_(True)
            stride = 5 if ids.numel() <= 8192 else 1
            for i in range(0, depth, stride):
                x = checkpoint(
                    segment, x, i, min(i + stride, depth), use_reentrant=True
                )
        else:
            x = segment(x, 0, depth)
        return self.inner.norm(x[cu[1:].long() - 1])


class RelicTrainer(Trainer):
    """Train Relic with variable-length attention and fused AdamW."""

    microbatches = staticmethod(packed_batches)
    train_tokens = 4096
    score_tokens = 12288
    fused_adam = True

    def __init__(self, letters: list[int], regression: bool = False) -> None:
        """Initialize the packed decoder and option readout."""
        self.torch = torch
        self.model = RelicDecision()
        self.regression = regression
        self.hidden_size = self.model.inner.config.hidden_size
        self.head = self.knots = None
        self.readout = self.model.model.lm_head.weight[letters[:2]].detach().float()

    def outputs(self, split: Split, batch: list[int]) -> torch.Tensor:
        """Compute option or regression logits in batch order."""
        ids = np.concatenate(
            [split.tokens[split.offsets[i] : split.offsets[i + 1]] for i in batch]
        )
        last = self.model.last(
            self.gpu(ids.astype(np.int64)), split.lengths[batch]
        ).float()
        if self.regression:
            assert self.head is not None
            return self.head(last)
        return last @ self.readout.T


class KroneckerRelic(Kronecker2B):
    """Kronecker with Relic-Y2K and a full regression scan."""

    name = "kronecker-relic-y2k"
    backbone = (MODEL, REVISION)
    trainer_class = RelicTrainer
    budget_regression_scan = False
