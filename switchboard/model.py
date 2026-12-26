"""A Qwen2 / Llama style decoder, written out so every tensor can be followed.

Two things differ from a textbook implementation:

1. The KV cache does not belong to the model. The caller passes a `KVView`, so
   the engine can keep the cache in fixed-size blocks and share blocks between
   requests.
2. Every linear layer can take a `lora` argument that picks a different LoRA
   adapter for every row of the batch.
"""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import torch
import torch.nn as nn
import torch.nn.functional as F

LORA_TARGETS = ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj")


@dataclass
class ModelConfig:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    rms_norm_eps: float = 1e-6
    rope_theta: float = 10000.0
    tie_word_embeddings: bool = False
    attention_bias: bool = True  # Qwen2 has bias on q, k and v. Llama has none.
    eos_token_ids: tuple[int, ...] = ()

    @classmethod
    def from_dict(cls, d: dict) -> ModelConfig:
        kind = d.get("model_type")
        if kind not in ("qwen2", "llama"):
            raise ValueError(f"unsupported model_type {kind!r}; use a qwen2 or llama checkpoint")
        # Newer transformers versions nest the RoPE settings, older ones do not.
        rope = d.get("rope_parameters") or d.get("rope_scaling") or {}
        if rope.get("rope_type", rope.get("type", "default")) != "default":
            raise ValueError(f"RoPE scaling is not supported: {rope}")
        if d.get("use_sliding_window"):
            raise ValueError("sliding window attention is not supported")
        eos = d.get("eos_token_id")
        eos = () if eos is None else tuple(eos) if isinstance(eos, list) else (eos,)
        heads = d["num_attention_heads"]
        return cls(
            vocab_size=d["vocab_size"],
            hidden_size=d["hidden_size"],
            intermediate_size=d["intermediate_size"],
            num_hidden_layers=d["num_hidden_layers"],
            num_attention_heads=heads,
            num_key_value_heads=d.get("num_key_value_heads") or heads,
            head_dim=d.get("head_dim") or d["hidden_size"] // heads,
            rms_norm_eps=d.get("rms_norm_eps", 1e-6),
            rope_theta=rope.get("rope_theta") or d.get("rope_theta") or 10000.0,
            tie_word_embeddings=d.get("tie_word_embeddings", False),
            attention_bias=kind == "qwen2" or bool(d.get("attention_bias")),
            eos_token_ids=eos,
        )


class KVView(Protocol):
    """What attention needs from a cache: store new keys/values, get all of them back."""

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...


class LoRABatch(Protocol):
    """Per-row adapters for one forward pass. See lora.py."""

    def delta(self, layer: int, target: str, x: torch.Tensor) -> torch.Tensor | None: ...


class RMSNorm(nn.Module):
    def __init__(self, dim: int, eps: float):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(dim))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        dtype = x.dtype
        x = x.float() if dtype in (torch.float16, torch.bfloat16) else x
        x = x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        return self.weight * x.to(dtype)


def rope_tables(cfg: ModelConfig, positions: torch.Tensor, dtype: torch.dtype) -> tuple[torch.Tensor, torch.Tensor]:
    """cos and sin for each position, shape (batch, 1, length, head_dim)."""
    steps = torch.arange(0, cfg.head_dim, 2, device=positions.device).float()
    inv_freq = 1.0 / (cfg.rope_theta ** (steps / cfg.head_dim))
    angles = positions[..., None].float() * inv_freq
    angles = torch.cat([angles, angles], dim=-1)[:, None]
    return angles.cos().to(dtype), angles.sin().to(dtype)


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    a, b = x.chunk(2, dim=-1)
    return x * cos + torch.cat([-b, a], dim=-1) * sin


def _linear(layer: nn.Linear, x: torch.Tensor, lora: LoRABatch | None, idx: int, name: str) -> torch.Tensor:
    y = layer(x)
    if lora is not None:
        delta = lora.delta(idx, name, x)
        if delta is not None:
            y = y + delta
    return y


class Attention(nn.Module):
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.cfg, self.idx = cfg, idx
        h, d, bias = cfg.hidden_size, cfg.head_dim, cfg.attention_bias
        self.q_proj = nn.Linear(h, cfg.num_attention_heads * d, bias=bias)
        self.k_proj = nn.Linear(h, cfg.num_key_value_heads * d, bias=bias)
        self.v_proj = nn.Linear(h, cfg.num_key_value_heads * d, bias=bias)
        self.o_proj = nn.Linear(cfg.num_attention_heads * d, h, bias=False)

    def forward(self, x, rope, mask, kv: KVView | None, lora):
        B, L, _ = x.shape
        c = self.cfg
        q = _linear(self.q_proj, x, lora, self.idx, "q_proj").view(B, L, -1, c.head_dim).transpose(1, 2)
        k = _linear(self.k_proj, x, lora, self.idx, "k_proj").view(B, L, -1, c.head_dim).transpose(1, 2)
        v = _linear(self.v_proj, x, lora, self.idx, "v_proj").view(B, L, -1, c.head_dim).transpose(1, 2)
        q, k = apply_rope(q, *rope), apply_rope(k, *rope)
        if kv is not None:
            k, v = kv.update(self.idx, k, v)
        groups = c.num_attention_heads // c.num_key_value_heads
        if groups > 1:  # grouped-query attention: several query heads share one k/v head
            k, v = k.repeat_interleave(groups, dim=1), v.repeat_interleave(groups, dim=1)
        out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask)
        out = out.transpose(1, 2).reshape(B, L, -1)
        return _linear(self.o_proj, out, lora, self.idx, "o_proj")


class MLP(nn.Module):
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.idx = idx
        self.gate_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.up_proj = nn.Linear(cfg.hidden_size, cfg.intermediate_size, bias=False)
        self.down_proj = nn.Linear(cfg.intermediate_size, cfg.hidden_size, bias=False)

    def forward(self, x, lora):
        gate = F.silu(_linear(self.gate_proj, x, lora, self.idx, "gate_proj"))
        up = _linear(self.up_proj, x, lora, self.idx, "up_proj")
        return _linear(self.down_proj, gate * up, lora, self.idx, "down_proj")


class Block(nn.Module):
    def __init__(self, cfg: ModelConfig, idx: int):
        super().__init__()
        self.input_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.self_attn = Attention(cfg, idx)
        self.post_attention_layernorm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.mlp = MLP(cfg, idx)

    def forward(self, x, rope, mask, kv, lora):
        x = x + self.self_attn(self.input_layernorm(x), rope, mask, kv, lora)
        return x + self.mlp(self.post_attention_layernorm(x), lora)


class Decoder(nn.Module):
    def __init__(self, cfg: ModelConfig):
        super().__init__()
        self.cfg = cfg
        self.embed_tokens = nn.Embedding(cfg.vocab_size, cfg.hidden_size)
        self.layers = nn.ModuleList(Block(cfg, i) for i in range(cfg.num_hidden_layers))
        self.norm = RMSNorm(cfg.hidden_size, cfg.rms_norm_eps)
        self.lm_head = nn.Linear(cfg.hidden_size, cfg.vocab_size, bias=False)
        if cfg.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @property
    def device(self) -> torch.device:
        return self.embed_tokens.weight.device

    @property
    def dtype(self) -> torch.dtype:
        return self.embed_tokens.weight.dtype

    def forward(
        self,
        ids: torch.Tensor,  # (batch, length)
        positions: torch.Tensor | None = None,  # (batch, length)
        mask: torch.Tensor | None = None,  # (batch, 1, length, total), True = may attend
        kv: KVView | None = None,
        lora: LoRABatch | None = None,
        logits_at: torch.Tensor | None = None,  # one index per row; None = logits everywhere
    ) -> torch.Tensor:
        B, L = ids.shape
        if positions is None:
            positions = torch.arange(L, device=ids.device).expand(B, L)
        if mask is None:
            mask = torch.ones(L, L, dtype=torch.bool, device=ids.device).tril()[None, None]
        rope = rope_tables(self.cfg, positions, self.dtype)
        x = self.embed_tokens(ids)
        for block in self.layers:
            x = block(x, rope, mask, kv, lora)
        x = self.norm(x)
        if logits_at is not None:
            x = x[torch.arange(B, device=x.device), logits_at]
        return self.lm_head(x)

    @classmethod
    def from_pretrained(cls, path: str | Path, dtype=torch.float32, device="cpu") -> Decoder:
        """Load a Hugging Face checkpoint folder (config.json + *.safetensors)."""
        from safetensors import safe_open

        path = Path(path)
        cfg = ModelConfig.from_dict(json.loads((path / "config.json").read_text()))
        with torch.device("meta"):
            model = cls(cfg)
        model = model.to_empty(device=device).to(dtype)
        if cfg.tie_word_embeddings:  # to_empty() breaks the tie
            model.lm_head.weight = model.embed_tokens.weight
        params = dict(model.named_parameters())
        missing = set(params)
        files = sorted(path.glob("*.safetensors"))
        if not files:
            raise FileNotFoundError(f"no .safetensors files in {path}")
        with torch.no_grad():
            for f in files:
                with safe_open(f, framework="pt") as reader:
                    for key in reader.keys():
                        name = key.removeprefix("model.")
                        if name in params:
                            params[name].copy_(reader.get_tensor(key))
                            missing.discard(name)
                        elif not (name == "lm_head.weight" and cfg.tie_word_embeddings):
                            raise KeyError(f"unexpected tensor {key} in {f.name}")
        if missing:
            raise KeyError(f"checkpoint is missing {sorted(missing)[:5]}")
        return model.eval()

    def save_pretrained(self, path: str | Path, hf_config: dict) -> None:
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for name, p in self.named_parameters():  # tied weights are listed once
            key = name if name.startswith("lm_head") else f"model.{name}"
            tensors[key] = p.detach().cpu().contiguous().clone()
        save_file(tensors, path / "model.safetensors", metadata={"format": "pt"})
        (path / "config.json").write_text(json.dumps(hf_config, indent=2))
