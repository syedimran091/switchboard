"""The engine: which requests run in the next step, and running them.

One step does two forward passes at most:
  - decode:  one new token for every request that has finished its prompt
  - prefill: up to `prefill_budget` prompt tokens for requests that have not

Requests join and leave between steps (continuous batching), so a short answer
does not wait for a long one, and a long prompt is split into chunks so it does
not stall everybody else.
"""

from __future__ import annotations

import itertools
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path

import torch

from .kv import BlockManager, KVPool, PagedView
from .lora import Adapter, AdapterBank
from .model import Decoder


@dataclass
class EngineConfig:
    max_batch: int = 16
    num_blocks: int = 512
    block_size: int = 16
    prefill_budget: int = 256  # prompt tokens per step, over all requests
    adapter_slots: int = 8
    max_rank: int = 16
    policy: str = "fair"  # "fair" (virtual token counters) or "fcfs"
    slot_patience: int = 64  # steps a request waits for an adapter slot before others are held back

    # The switches below exist so that bench/ can turn one idea off at a time.
    prefix_cache: bool = True
    isolate_adapters: bool = True  # False is a bug on purpose, see kv.py
    continuous: bool = True  # False = static batching
    mix_adapters: bool = True  # False = one adapter per batch

    def __post_init__(self):
        if self.policy not in ("fair", "fcfs"):
            raise ValueError(f"unknown policy {self.policy!r}")


@dataclass
class Sampling:
    max_tokens: int = 64
    temperature: float = 0.0  # 0 = always the most likely token
    top_p: float = 1.0
    seed: int | None = None
    ignore_eos: bool = False


@dataclass(eq=False)
class Request:
    id: int
    prompt: list[int]
    adapter: str | None
    sampling: Sampling
    arrival: float
    output: list[int] = field(default_factory=list)
    computed: int = 0  # tokens whose keys and values are in the cache
    blocks: list[int] = field(default_factory=list)
    slot: int = 0
    slot_wait: int = 0
    cached_tokens: int = 0  # prompt tokens served from the prefix cache
    preemptions: int = 0
    finish_reason: str | None = None
    first_token_at: float | None = None
    finished_at: float | None = None
    rng: torch.Generator | None = None

    @property
    def tokens(self) -> list[int]:
        return self.prompt + self.output

    @property
    def length(self) -> int:
        return len(self.prompt) + len(self.output)

    @property
    def ttft(self) -> float:
        """Time to first token."""
        return self.first_token_at - self.arrival

    @property
    def latency(self) -> float:
        return self.finished_at - self.arrival


class FairShare:
    """Virtual token counters, from "Fairness in Serving Large Language Models"
    (Sheng et al., OSDI 2024). Each tenant's counter grows with the work done for
    it, and the waiting tenant with the smallest counter goes next.
    """

    INPUT, OUTPUT = 1.0, 2.0  # an output token costs more than an input token

    def __init__(self):
        self.used: dict[str | None, float] = {}

    def on_arrival(self, tenant: str | None, active: set[str | None]) -> None:
        # A tenant that was away does not get to spend the time it was idle.
        if tenant not in active:
            floor = min((self.used.get(t, 0.0) for t in active), default=0.0)
            self.used[tenant] = max(self.used.get(tenant, 0.0), floor)

    def charge(self, tenant: str | None, inputs: int = 0, outputs: int = 0) -> None:
        self.used[tenant] = self.used.get(tenant, 0.0) + inputs * self.INPUT + outputs * self.OUTPUT


class Engine:
    def __init__(self, model: Decoder, config: EngineConfig | None = None, clock=time.perf_counter):
        self.model, self.cfg, self.clock = model, config or EngineConfig(), clock
        c = self.cfg
        self.blocks = BlockManager(c.num_blocks, c.block_size, c.prefix_cache, c.isolate_adapters)
        self.pool = KVPool(model.cfg, c.num_blocks, c.block_size, model.dtype, model.device)
        self.bank = AdapterBank(model.cfg, c.adapter_slots, c.max_rank, model.dtype, model.device)
        self.fair = FairShare()
        self.waiting: deque[Request] = deque()
        self.running: list[Request] = []
        self.stats = dict.fromkeys(
            ("steps", "prefill_tokens", "cached_tokens", "output_tokens", "preemptions", "batch_rows", "mixed_steps"), 0
        )
        self._ids = itertools.count()

    # ------------------------------------------------------------ public API

    def add_adapter(self, name: str, adapter: Adapter | str | Path) -> None:
        self.bank.register(name, adapter)

    def submit(
        self, prompt: list[int], adapter: str | None = None, sampling: Sampling | None = None, arrival: float | None = None
    ) -> Request:
        s = sampling or Sampling()
        if not prompt:
            raise ValueError("the prompt is empty")
        if s.max_tokens < 1:
            raise ValueError("max_tokens must be at least 1")
        if adapter is not None and adapter not in self.bank.registry:
            raise KeyError(f"unknown adapter {adapter!r}")
        capacity = self.cfg.num_blocks * self.cfg.block_size
        if len(prompt) + s.max_tokens > capacity:
            raise ValueError(f"prompt + max_tokens is {len(prompt) + s.max_tokens}, the cache holds {capacity}")
        r = Request(next(self._ids), list(prompt), adapter, s, self.clock() if arrival is None else arrival)
        if s.temperature > 0:
            r.rng = torch.Generator()
            r.rng.manual_seed(s.seed) if s.seed is not None else r.rng.seed()
        active = {q.adapter for q in itertools.chain(self.waiting, self.running)}
        self.fair.on_arrival(adapter, active)
        self.waiting.append(r)
        return r

    def abort(self, r: Request) -> None:
        if r in self.running:
            self._finish(r, "abort")
        elif r in self.waiting:
            self.waiting.remove(r)
            r.finish_reason, r.finished_at = "abort", self.clock()

    @property
    def busy(self) -> bool:
        return bool(self.waiting or self.running)

    def run(self) -> None:
        while self.busy:
            self.step()

    @torch.inference_mode()
    def step(self) -> list[Request]:
        """Advance everything by one step. Returns the requests that got a token."""
        self._admit()
        decode = [r for r in self.running if r.length - r.computed == 1]
        decode = self._grow(decode)
        prefill, budget = [], self.cfg.prefill_budget
        for r in self.running:
            todo = r.length - r.computed
            if todo > 1 and budget > 0:
                prefill.append((r, min(todo, budget)))
                budget -= min(todo, budget)
        touched = []
        if decode:
            touched += self._forward([(r, 1) for r in decode])
        if prefill:
            touched += self._forward(prefill)
        self.stats["steps"] += 1
        return touched

    # ------------------------------------------------------------ scheduling

    def _candidates(self) -> list[Request]:
        if self.cfg.policy == "fcfs":
            return list(self.waiting)
        used = self.fair.used
        return sorted(self.waiting, key=lambda r: used[r.adapter])  # stable: FCFS inside a tenant

    def _admit(self) -> None:
        c = self.cfg
        if not c.continuous and self.running:
            return
        while self.waiting and len(self.running) < c.max_batch:
            chosen = None
            for r in self._candidates():
                if not c.mix_adapters and self.running and r.adapter != self.running[0].adapter:
                    if c.policy == "fcfs":
                        return  # strict order: wait until the current adapter's batch has drained
                    continue
                if self.bank.available(r.adapter):
                    chosen = r
                    break
                r.slot_wait += 1
                if r.slot_wait > c.slot_patience:
                    return  # let running requests finish, so that a slot comes free
            if chosen is None or not self._start(chosen):
                return

    def _start(self, r: Request) -> bool:
        tokens = r.tokens
        shared = self.blocks.match_prefix(tokens, r.adapter)
        fresh = self.blocks.allocate(self._blocks_for(r.length) - len(shared))
        if fresh is None:
            self.blocks.release(shared)
            return False
        r.blocks = shared + fresh
        r.computed = len(shared) * self.cfg.block_size
        r.cached_tokens = max(r.cached_tokens, r.computed)
        r.slot = self.bank.acquire(r.adapter)
        r.slot_wait = 0
        self.waiting.remove(r)
        self.running.append(r)
        self.stats["cached_tokens"] += r.computed
        if r.preemptions == 0:
            self.fair.charge(r.adapter, inputs=len(r.prompt))
        return True

    def _blocks_for(self, tokens: int) -> int:
        return -(-tokens // self.cfg.block_size)

    def _grow(self, decode: list[Request]) -> list[Request]:
        """Give every decoding request room for one more token, preempting if needed."""
        ready = []
        for r in decode:
            if r not in self.running:
                continue  # preempted while making room for an earlier one
            while len(r.blocks) < self._blocks_for(r.length):
                new = self.blocks.allocate(1)
                if new is not None:
                    r.blocks += new
                    continue
                victim = self.running[-1]  # the last one in has the least work to redo
                self._preempt(victim)
                if victim is r:
                    break
            if r in self.running:
                ready.append(r)
        return [r for r in ready if r in self.running]

    def _drop(self, r: Request) -> None:
        self.blocks.publish(r.tokens[: r.computed], r.blocks, r.adapter)
        self.blocks.release(r.blocks)
        self.bank.release(r.adapter)
        self.running.remove(r)
        r.blocks, r.computed, r.slot = [], 0, 0

    def _preempt(self, r: Request) -> None:
        """Take a request out and compute it again later. Its tokens are kept."""
        self._drop(r)
        r.preemptions += 1
        self.stats["preemptions"] += 1
        self.waiting.appendleft(r)

    def _finish(self, r: Request, reason: str) -> None:
        self._drop(r)
        r.finish_reason, r.finished_at = reason, self.clock()

    # --------------------------------------------------------------- compute

    def _forward(self, rows: list[tuple[Request, int]]) -> list[Request]:
        dev = self.model.device
        B, L = len(rows), max(n for _, n in rows)
        ids = torch.zeros(B, L, dtype=torch.long)
        pos = torch.zeros(B, L, dtype=torch.long)
        valid = torch.zeros(B, L, dtype=torch.bool)
        for i, (r, n) in enumerate(rows):
            ids[i, :n] = torch.tensor(r.tokens[r.computed : r.computed + n])
            pos[i, :n] = torch.arange(r.computed, r.computed + n)
            valid[i, :n] = True
        width = self._blocks_for(max(r.computed + n for r, n in rows))
        tables = torch.tensor([(r.blocks[:width] + [0] * width)[:width] for r, _ in rows])
        # Column j of the gathered cache holds position j, so "may attend" is just j <= position.
        cols = torch.arange(width * self.cfg.block_size)
        mask = (cols[None, None, :] <= pos[:, :, None])[:, None]
        last = torch.tensor([n - 1 for _, n in rows])

        ids, pos, valid, tables, mask, last = (t.to(dev) for t in (ids, pos, valid, tables, mask, last))
        slots = [r.slot for r, _ in rows]
        logits = self.model(
            ids,
            pos,
            mask,
            kv=PagedView(self.pool, tables, pos, valid),
            lora=self.bank.batch(slots),
            logits_at=last,
        )

        st = self.stats
        st["batch_rows"] += B
        st["mixed_steps"] += len(set(slots)) > 1
        done = []
        for i, (r, n) in enumerate(rows):
            prompt_part = r.computed < len(r.prompt)
            if n > 1 or prompt_part:
                st["prefill_tokens"] += n
            r.computed += n
            if prompt_part:
                self.blocks.publish(r.tokens[: r.computed], r.blocks, r.adapter)
            if r.computed == r.length:
                done.append((i, r))
        if done:
            self._sample(logits, done)
        return [r for _, r in done]

    def _sample(self, logits: torch.Tensor, done: list[tuple[int, Request]]) -> None:
        greedy = logits.argmax(-1).tolist()
        now = self.clock()
        for i, r in done:
            s = r.sampling
            token = greedy[i] if s.temperature <= 0 else pick(logits[i], s.temperature, s.top_p, r.rng)
            r.output.append(token)
            self.fair.charge(r.adapter, outputs=1)
            self.stats["output_tokens"] += 1
            if r.first_token_at is None:
                r.first_token_at = now
            if token in self.model.cfg.eos_token_ids and not s.ignore_eos:
                self._finish(r, "stop")
            elif len(r.output) >= s.max_tokens:
                self._finish(r, "length")


def pick(logits: torch.Tensor, temperature: float, top_p: float, rng: torch.Generator) -> int:
    probs = torch.softmax(logits.float().cpu() / temperature, -1)
    if top_p < 1.0:
        p, order = probs.sort(descending=True)
        p[p.cumsum(-1) - p > top_p] = 0.0  # keep the smallest set that reaches top_p
        return int(order[torch.multinomial(p / p.sum(), 1, generator=rng)])
    return int(torch.multinomial(probs, 1, generator=rng))
