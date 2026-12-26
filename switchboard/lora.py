"""LoRA from scratch: the training layer, the file format, and batched serving.

LoRA keeps the big weight W frozen and learns a small change B @ A, where A is
(rank, in) and B is (out, rank). The output is  W x + scale * B (A x).

Serving many adapters from one base model works because W is the same for every
request. Only the small second term differs, and it can be computed with a
different A and B for each row of the batch.
"""

from __future__ import annotations

import json
import math
from collections import OrderedDict
from dataclasses import dataclass
from pathlib import Path

import torch
import torch.nn as nn

from .model import LORA_TARGETS, Decoder, ModelConfig

_PEFT_PREFIX = "base_model.model.model"


def _module(target: str) -> str:
    return "self_attn" if target in ("q_proj", "k_proj", "v_proj", "o_proj") else "mlp"


def _shapes(cfg: ModelConfig) -> dict[str, tuple[int, int]]:
    """(in, out) of every layer that can carry an adapter."""
    h, m = cfg.hidden_size, cfg.intermediate_size
    q, kv = cfg.num_attention_heads * cfg.head_dim, cfg.num_key_value_heads * cfg.head_dim
    return {
        "q_proj": (h, q),
        "k_proj": (h, kv),
        "v_proj": (h, kv),
        "o_proj": (q, h),
        "gate_proj": (h, m),
        "up_proj": (h, m),
        "down_proj": (m, h),
    }


@dataclass
class Adapter:
    """Adapter weights on the CPU. Keys are (layer, target)."""

    rank: int
    alpha: float
    a: dict[tuple[int, str], torch.Tensor]
    b: dict[tuple[int, str], torch.Tensor]

    @property
    def scale(self) -> float:
        return self.alpha / self.rank

    @property
    def nbytes(self) -> int:
        return sum(t.numel() * t.element_size() for d in (self.a, self.b) for t in d.values())

    def save(self, path: str | Path, base_model: str = "") -> None:
        """Write the PEFT format, so PEFT and vLLM can load the same adapter."""
        from safetensors.torch import save_file

        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        tensors = {}
        for (layer, target), a in self.a.items():
            stem = f"{_PEFT_PREFIX}.layers.{layer}.{_module(target)}.{target}"
            tensors[f"{stem}.lora_A.weight"] = a.contiguous()
            tensors[f"{stem}.lora_B.weight"] = self.b[layer, target].contiguous()
        save_file(tensors, path / "adapter_model.safetensors", metadata={"format": "pt"})
        config = {
            "peft_type": "LORA",
            "task_type": "CAUSAL_LM",
            "base_model_name_or_path": base_model,
            "r": self.rank,
            "lora_alpha": self.alpha,
            "lora_dropout": 0.0,
            "bias": "none",
            "target_modules": sorted({t for _, t in self.a}),
            "inference_mode": True,
            "fan_in_fan_out": False,
            "use_rslora": False,
            "use_dora": False,
        }
        (path / "adapter_config.json").write_text(json.dumps(config, indent=2))

    @classmethod
    def load(cls, path: str | Path) -> Adapter:
        from safetensors import safe_open

        path = Path(path)
        cfg = json.loads((path / "adapter_config.json").read_text())
        for flag in ("use_rslora", "use_dora", "modules_to_save", "rank_pattern", "alpha_pattern"):
            if cfg.get(flag):
                raise ValueError(f"{path.name}: adapter option {flag} is not supported")
        a, b = {}, {}
        with safe_open(path / "adapter_model.safetensors", framework="pt") as f:
            for key in f.keys():
                parts = key.split(".")
                layer, target, side = int(parts[parts.index("layers") + 1]), parts[-3], parts[-2]
                if target not in LORA_TARGETS:
                    raise ValueError(f"{path.name}: target {target} is not supported")
                (a if side == "lora_A" else b)[layer, target] = f.get_tensor(key)
        if a.keys() != b.keys():
            raise ValueError(f"{path.name}: lora_A and lora_B do not match")
        return cls(rank=cfg["r"], alpha=cfg["lora_alpha"], a=a, b=b)


# --------------------------------------------------------------------- training


class LoRALinear(nn.Module):
    """Wraps a frozen linear layer and trains only A and B."""

    def __init__(self, base: nn.Linear, rank: int, alpha: float):
        super().__init__()
        self.base, self.scale = base, alpha / rank
        kw = dict(device=base.weight.device, dtype=torch.float32)
        self.lora_a = nn.Parameter(torch.empty(rank, base.in_features, **kw))
        self.lora_b = nn.Parameter(torch.zeros(base.out_features, rank, **kw))
        # B starts at zero, so training starts from exactly the base model.
        nn.init.kaiming_uniform_(self.lora_a, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.base(x) + ((x.to(self.lora_a.dtype) @ self.lora_a.T) @ self.lora_b.T * self.scale).to(x.dtype)


def inject(model: Decoder, rank: int, alpha: float, targets=LORA_TARGETS) -> list[nn.Parameter]:
    """Freeze the model, add LoRA layers, and return the parameters to train."""
    model.requires_grad_(False)
    params = []
    for block in model.layers:
        for target in targets:
            parent = getattr(block, _module(target))
            layer = LoRALinear(getattr(parent, target), rank, alpha)
            setattr(parent, target, layer)
            params += [layer.lora_a, layer.lora_b]
    return params


def extract(model: Decoder, rank: int, alpha: float) -> Adapter:
    """Take the trained adapter out and put the original layers back."""
    a, b = {}, {}
    for i, block in enumerate(model.layers):
        for target in LORA_TARGETS:
            parent = getattr(block, _module(target))
            layer = getattr(parent, target)
            if isinstance(layer, LoRALinear):
                a[i, target] = layer.lora_a.detach().cpu().clone()
                b[i, target] = layer.lora_b.detach().cpu().clone()
                setattr(parent, target, layer.base)
    return Adapter(rank=rank, alpha=alpha, a=a, b=b)


def merge(model: Decoder, adapter: Adapter, sign: int = 1) -> None:
    """Add the adapter into the weights (or take it out again with sign=-1).

    This is the classic way to serve one adapter at full speed. bench/ uses it
    as a baseline: merging is fast for one customer and expensive to switch.
    """
    with torch.no_grad():
        for (i, target), a in adapter.a.items():
            w = getattr(getattr(model.layers[i], _module(target)), target).weight
            delta = adapter.b[i, target].to(w.device).float() @ a.to(w.device).float()
            w += (sign * adapter.scale * delta).to(w.dtype)


# ---------------------------------------------------------------------- serving


class AdapterBank:
    """A fixed number of adapter slots on the device, filled on demand.

    Slot 0 is all zeros and means "no adapter". Every other slot holds one
    adapter, padded with zeros up to `max_rank`, so adapters of different ranks
    can share a batch. When all slots are taken, the least recently used adapter
    that no running request needs is replaced.
    """

    def __init__(self, cfg: ModelConfig, slots: int, max_rank: int, dtype, device):
        self.cfg, self.max_rank, self.num_slots = cfg, max_rank, slots
        self.registry: dict[str, Adapter | Path] = {}
        self.slot_of: OrderedDict[str, int] = OrderedDict()  # least recently used first
        self.users: dict[str, int] = {}
        self._free = list(range(slots, 0, -1))
        self.loads = 0
        self.a, self.b = {}, {}
        for i in range(cfg.num_hidden_layers):
            for target, (n_in, n_out) in _shapes(cfg).items():
                self.a[i, target] = torch.zeros(slots + 1, max_rank, n_in, dtype=dtype, device=device)
                self.b[i, target] = torch.zeros(slots + 1, n_out, max_rank, dtype=dtype, device=device)

    def register(self, name: str, adapter: Adapter | str | Path) -> None:
        if name in self.registry:
            raise ValueError(f"adapter {name!r} is already registered")
        if isinstance(adapter, Adapter):
            self._check(name, adapter)
        else:
            adapter = Path(adapter)
        self.registry[name] = adapter

    def _check(self, name: str, adapter: Adapter) -> None:
        if adapter.rank > self.max_rank:
            raise ValueError(f"adapter {name!r} has rank {adapter.rank}, the limit is {self.max_rank}")
        shapes = _shapes(self.cfg)
        for (layer, target), a in adapter.a.items():
            n_in, n_out = shapes[target]
            b = adapter.b[layer, target]
            if layer >= self.cfg.num_hidden_layers or a.shape != (adapter.rank, n_in) or b.shape != (n_out, adapter.rank):
                raise ValueError(f"adapter {name!r} was trained for a different base model")

    def available(self, name: str | None) -> bool:
        """Could a request for this adapter start right now?"""
        if name is None or name in self.slot_of or self._free:
            return True
        return any(self.users.get(n, 0) == 0 for n in self.slot_of)

    def acquire(self, name: str | None) -> int:
        """Pin the adapter in a slot, loading it first if needed."""
        if name is None:
            return 0
        if name not in self.slot_of:
            adapter = self.registry[name]
            if isinstance(adapter, Path):
                adapter = Adapter.load(adapter)
                self._check(name, adapter)
                self.registry[name] = adapter
            if self._free:
                slot = self._free.pop()
            else:
                victim = next(n for n in self.slot_of if self.users.get(n, 0) == 0)
                slot = self.slot_of.pop(victim)
            self._write(slot, adapter)
            self.slot_of[name] = slot
        self.slot_of.move_to_end(name)
        self.users[name] = self.users.get(name, 0) + 1
        return self.slot_of[name]

    def release(self, name: str | None) -> None:
        if name is not None:
            assert self.users[name] > 0, "adapter released twice"
            self.users[name] -= 1

    def _write(self, slot: int, adapter: Adapter) -> None:
        self.loads += 1
        r = adapter.rank
        for key in self.a:
            self.a[key][slot].zero_()
            self.b[key][slot].zero_()
            if key in adapter.a:
                self.a[key][slot, :r].copy_(adapter.a[key])
                # The scale goes into B once, so serving never has to look it up.
                self.b[key][slot, :, :r].copy_(adapter.b[key] * adapter.scale)

    def batch(self, slots: list[int]) -> BankBatch | None:
        return BankBatch(self, slots) if any(slots) else None


class BankBatch:
    """The adapters of one batch: row i of the input uses slot slots[i]."""

    def __init__(self, bank: AdapterBank, slots: list[int]):
        self.bank = bank
        self.same = slots[0] if len(set(slots)) == 1 else None
        self.slots = torch.tensor(slots, device=next(iter(bank.a.values())).device)

    def delta(self, layer: int, target: str, x: torch.Tensor) -> torch.Tensor:
        a, b = self.bank.a[layer, target], self.bank.b[layer, target]
        if self.same is not None:  # whole batch on one adapter: plain matrix products
            return (x @ a[self.same].T) @ b[self.same].T
        # One A and one B per row, multiplied in a single batched operation.
        return torch.bmm(torch.bmm(x, a[self.slots].mT), b[self.slots].mT)
