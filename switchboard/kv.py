"""Paged KV cache: fixed-size blocks, reference counts and prefix reuse.

The idea comes from vLLM's PagedAttention. Instead of one long buffer per
request, keys and values live in a pool of small blocks. A request owns a list
of block ids, so no memory is wasted on a length it never reaches, and two
requests that start with the same tokens can point at the same blocks.

Prefix reuse needs a key for "same tokens". With LoRA that key must include the
adapter: the same tokens under two adapters give different keys and values.
`BlockManager(isolate_adapters=False)` turns that off, only so that
bench/isolation.py can measure what goes wrong.
"""

from __future__ import annotations

import hashlib
from collections import OrderedDict
from dataclasses import dataclass

import torch

from .model import ModelConfig


def chain_hash(parent: bytes, tokens: list[int], salt: str) -> bytes:
    """Hash of a block that also covers every block before it."""
    h = hashlib.sha256(parent)
    h.update(salt.encode() + b"\0")
    h.update(b",".join(str(t).encode() for t in tokens))
    return h.digest()


@dataclass
class Block:
    refs: int = 0
    key: bytes | None = None  # set once the block is full and can be reused


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, prefix_cache: bool = True, isolate_adapters: bool = True):
        self.block_size = block_size
        self.prefix_cache = prefix_cache
        self.isolate_adapters = isolate_adapters
        self.blocks = [Block() for _ in range(num_blocks)]
        # Blocks nobody uses, oldest first. They keep their contents until they
        # are handed out again, so a later request can still pick them up.
        self.free: OrderedDict[int, None] = OrderedDict((i, None) for i in range(num_blocks))
        self.by_key: dict[bytes, int] = {}

    @property
    def num_free(self) -> int:
        return len(self.free)

    def _keys(self, tokens: list[int], adapter: str | None) -> list[bytes]:
        salt = (adapter or "") if self.isolate_adapters else ""
        keys, parent = [], b""
        for i in range(len(tokens) // self.block_size):
            parent = chain_hash(parent, tokens[i * self.block_size : (i + 1) * self.block_size], salt)
            keys.append(parent)
        return keys

    def match_prefix(self, tokens: list[int], adapter: str | None) -> list[int]:
        """Take a reference on every cached block that matches the start of `tokens`.

        The last token is never served from the cache: its logits are needed to
        pick the next token, so it has to go through the model.
        """
        if not self.prefix_cache:
            return []
        found = []
        for key in self._keys(tokens[:-1], adapter):
            block_id = self.by_key.get(key)
            if block_id is None:
                break
            self.blocks[block_id].refs += 1
            self.free.pop(block_id, None)
            found.append(block_id)
        return found

    def allocate(self, n: int) -> list[int] | None:
        """n fresh blocks, or None (and no change) if there are not enough."""
        if n > len(self.free):
            return None
        out = []
        for _ in range(n):
            block_id, _ = self.free.popitem(last=False)
            block = self.blocks[block_id]
            if block.key is not None:  # evict what was cached here
                self.by_key.pop(block.key, None)
                block.key = None
            block.refs = 1
            out.append(block_id)
        return out

    def release(self, block_ids: list[int]) -> None:
        # Last block first, so the start of a prompt (the part most likely to be
        # shared) is evicted last.
        for block_id in reversed(block_ids):
            block = self.blocks[block_id]
            assert block.refs > 0, "block released twice"
            block.refs -= 1
            if block.refs == 0:
                self.free[block_id] = None

    def publish(self, tokens: list[int], block_ids: list[int], adapter: str | None, start: int = 0) -> None:
        """Make full blocks findable. `tokens` are the tokens already in the cache."""
        if not self.prefix_cache:
            return
        for i, key in enumerate(self._keys(tokens, adapter)):
            if i < start:
                continue
            block = self.blocks[block_ids[i]]
            if block.key is None and key not in self.by_key:
                block.key = key
                self.by_key[key] = block_ids[i]


class KVPool:
    """The tensors behind the block ids: (layers, blocks, block_size, kv_heads, head_dim)."""

    def __init__(self, cfg: ModelConfig, num_blocks: int, block_size: int, dtype, device):
        shape = (cfg.num_hidden_layers, num_blocks, block_size, cfg.num_key_value_heads, cfg.head_dim)
        self.k = torch.zeros(shape, dtype=dtype, device=device)
        self.v = torch.zeros(shape, dtype=dtype, device=device)
        self.block_size = block_size

    @property
    def nbytes(self) -> int:
        return 2 * self.k.numel() * self.k.element_size()


class PagedView:
    """One forward pass over the pool: write the new tokens, read whole contexts.

    `tables` is (batch, blocks) of block ids. Short rows are padded with 0 and
    the attention mask hides the padding.

    vLLM has GPU kernels that attend over scattered blocks directly. Here the
    blocks are gathered into one tensor first. That is an extra copy per layer,
    in exchange for plain PyTorch that runs on a CPU as well.
    """

    def __init__(self, pool: KVPool, tables: torch.Tensor, positions: torch.Tensor, valid: torch.Tensor):
        self.pool, self.tables = pool, tables
        rows = torch.arange(tables.shape[0], device=tables.device)[:, None].expand_as(positions)
        self.rows, self.cols = rows[valid], (positions[valid])
        self.block_ids = tables[self.rows, self.cols // pool.block_size]
        self.offsets = self.cols % pool.block_size
        self.valid = valid

    def update(self, layer: int, k: torch.Tensor, v: torch.Tensor):
        out = []
        for pool, new in ((self.pool.k[layer], k), (self.pool.v[layer], v)):
            new = new.transpose(1, 2)  # (batch, length, heads, dim)
            pool[self.block_ids, self.offsets] = new[self.valid]
            full = pool[self.tables]  # (batch, blocks, block_size, heads, dim)
            out.append(full.flatten(1, 2).transpose(1, 2))
        return out[0], out[1]
