"""How fast is one shared engine compared with the usual ways to serve many fine-tunes?

    python -m bench.serving --part throughput
    python -m bench.serving --part fairness

Every setup runs on this same engine with one idea switched off, so the numbers
compare ideas and not code bases. Speed does not depend on what the weights say,
so without --model this uses random weights in the exact shape of Qwen2.5-0.5B
and always generates the full number of tokens.

The setups:
  one at a time      every request alone, in order of arrival
  static batches     a batch with mixed adapters starts, and the next waits until all of it is done
  one adapter/batch  continuous batching, but a batch only holds one customer
  merged weights     add a customer's adapter into the weights, serve all of its
                     requests as plain base-model batches, take it out, next. Only
                     possible when all requests are known up front.
  switchboard        continuous batching with a different adapter on every row
  no cache           the same without prefix reuse
  no lora            the same requests on the base model: the upper limit
"""

from __future__ import annotations

import argparse
import json
import platform
import random
import statistics
import time
from pathlib import Path

import torch

from switchboard import Adapter, Decoder, Engine, EngineConfig, ModelConfig, Sampling
from switchboard.lora import _shapes, merge

SHAPES = {
    "qwen2.5-0.5b": dict(
        vocab_size=151936,
        hidden_size=896,
        intermediate_size=4864,
        num_hidden_layers=24,
        num_attention_heads=14,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    ),
    "small": dict(
        vocab_size=8192,
        hidden_size=512,
        intermediate_size=1536,
        num_hidden_layers=6,
        num_attention_heads=8,
        num_key_value_heads=2,
        tie_word_embeddings=True,
    ),
}


def random_model(shape: str, dtype, device) -> Decoder:
    cfg = ModelConfig.from_dict({"model_type": "qwen2", "rope_theta": 1e6, **SHAPES[shape]})
    torch.manual_seed(0)
    model = Decoder(cfg)
    for w in model.parameters():
        if w.dim() > 1:
            torch.nn.init.normal_(w, std=0.02)
    return model.to(device, dtype).eval()


def random_adapter(cfg: ModelConfig, rank: int, seed: int) -> Adapter:
    g = torch.Generator().manual_seed(seed)
    a, b = {}, {}
    for i in range(cfg.num_hidden_layers):
        for t, (n_in, n_out) in _shapes(cfg).items():
            a[i, t] = torch.randn(rank, n_in, generator=g) * 0.01
            b[i, t] = torch.randn(n_out, rank, generator=g) * 0.01
    return Adapter(rank, rank, a, b)


def make_load(n: int, names: list[str], seed: int, vocab: int, system: int, skew: float = 1.0) -> list[dict]:
    """Requests with a shared system prompt. Customer popularity follows 1 / place ** skew."""
    rng = random.Random(seed)
    shared = [rng.randrange(vocab) for _ in range(system)]
    weights = [1 / (i + 1) ** skew for i in range(len(names))]
    return [
        dict(
            prompt=shared + [rng.randrange(vocab) for _ in range(rng.randint(16, 64))],
            adapter=rng.choices(names, weights)[0],
            max_tokens=rng.randint(8, 48),
        )
        for _ in range(n)
    ]


def sync():
    if torch.cuda.is_available():
        torch.cuda.synchronize()


def summary(reqs, seconds: float) -> dict:
    ttft = sorted(r.ttft for r in reqs)
    return dict(
        output_tokens=sum(len(r.output) for r in reqs),
        seconds=round(seconds, 3),
        tokens_per_s=round(sum(len(r.output) for r in reqs) / seconds, 2),
        ttft_p50=round(statistics.median(ttft), 3),
        ttft_max=round(ttft[-1], 3),
        latency_p50=round(statistics.median(r.latency for r in reqs), 3),
    )


class Bench:
    def __init__(self, model: Decoder, adapters: dict[str, Adapter], batch: int):
        self.model, self.adapters, self.batch = model, adapters, batch

    def engine(self, **kw) -> Engine:
        kw = {"max_batch": self.batch, "num_blocks": 40 * self.batch, "adapter_slots": len(self.adapters), "max_rank": 8, **kw}
        eng = Engine(self.model, EngineConfig(**kw))
        for n, a in self.adapters.items():
            eng.add_adapter(n, a)
            eng.bank.acquire(n)  # load every adapter before the clock starts
            eng.bank.release(n)
        return eng

    def _run(self, load, lora=True, **kw) -> dict:
        eng = self.engine(**kw)
        sync()
        start = time.perf_counter()
        reqs = [eng.submit(q["prompt"], q["adapter"] if lora else None, Sampling(q["max_tokens"], ignore_eos=True)) for q in load]
        eng.run()
        sync()
        return summary(reqs, time.perf_counter() - start)

    def _merged(self, load) -> dict:
        eng = self.engine()
        sync()
        start, reqs, merging = time.perf_counter(), [], 0.0
        for name in dict.fromkeys(q["adapter"] for q in load):
            t = time.perf_counter()
            merge(self.model, self.adapters[name])
            sync()
            merging += time.perf_counter() - t
            # The cache was filled by other weights, so it has to be dropped.
            eng.blocks.by_key.clear()
            for b in eng.blocks.blocks:
                b.key = None
            for q in load:
                if q["adapter"] == name:
                    reqs.append(eng.submit(q["prompt"], None, Sampling(q["max_tokens"], ignore_eos=True), arrival=start))
            eng.run()
            t = time.perf_counter()
            merge(self.model, self.adapters[name], sign=-1)
            sync()
            merging += time.perf_counter() - t
        return summary(reqs, time.perf_counter() - start) | {"merging_seconds": round(merging, 3)}

    def setups(self) -> dict:
        return {
            "one at a time": lambda q: self._run(q, max_batch=1, policy="fcfs"),
            "static batches": lambda q: self._run(q, continuous=False, policy="fcfs"),
            "one adapter/batch": lambda q: self._run(q, mix_adapters=False),
            "merged weights": self._merged,
            "switchboard": lambda q: self._run(q),
            "no cache": lambda q: self._run(q, prefix_cache=False),
            "no lora": lambda q: self._run(q, lora=False),
        }


def throughput(b: Bench, a) -> dict:
    names = list(b.adapters)
    warm = make_load(4, names, 99, b.model.cfg.vocab_size, a.system)
    b._run(warm)
    rows = {}
    for rep in range(a.repeats):  # setups take turns in random order, so a slow moment can hit any of them
        load = make_load(a.requests, names, rep, b.model.cfg.vocab_size, a.system)
        setups = [(k, f) for k, f in b.setups().items() if not a.only or k in a.only]
        random.Random(rep).shuffle(setups)
        for label, run in setups:
            rows.setdefault(label, []).append(run(load))
            print(f"run {rep}  {label:18s} {rows[label][-1]}", flush=True)
    return {label: runs for label, runs in rows.items()}


def send(eng: Engine, q: dict, arrival: float):
    return eng.submit(q["prompt"], q["adapter"], Sampling(q["max_tokens"], ignore_eos=True), arrival=arrival)


def fairness(b: Bench, a) -> dict:
    """One customer dumps a big job at once while the others send a request now and then."""
    names = list(b.adapters)
    vocab, out = b.model.cfg.vocab_size, {"fcfs": [], "fair": []}
    for rep in range(a.repeats):
        flood = make_load(a.requests, names[:1], 2 * rep, vocab, a.system)
        quiet = make_load(a.quiet, names[1:], 2 * rep + 1, vocab, a.system, skew=0)
        for policy in random.Random(rep).sample(list(out), 2):
            eng = b.engine(policy=policy)
            start = time.perf_counter()
            busy = [send(eng, q, start) for q in flood]
            due = [(start + (i + 1) * a.every, q) for i, q in enumerate(quiet)]
            others = []
            while eng.busy or due:
                while due and due[0][0] <= time.perf_counter():
                    at, q = due.pop(0)
                    others.append(send(eng, q, at))
                if eng.busy:
                    eng.step()
                else:
                    time.sleep(0.001)
            total = time.perf_counter() - start
            run = dict(quiet=summary(others, total), busy=summary(busy, total), all=summary(busy + others, total))
            out[policy].append(run)
            print(f"run {rep}  {policy}  quiet {run['quiet']}  all {run['all']}", flush=True)
    return out


def machine() -> dict:
    if torch.cuda.is_available():
        name = torch.cuda.get_device_name()
    else:
        info = Path("/proc/cpuinfo")
        lines = info.read_text().splitlines() if info.exists() else []
        name = next((x.split(":")[1].strip() for x in lines if x.startswith("model name")), platform.processor())
        name = f"CPU, {torch.get_num_threads()} threads, {name}"
    return {"device": name, "torch": torch.__version__, "python": platform.python_version()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--part", choices=("throughput", "fairness"), required=True)
    p.add_argument("--shape", choices=SHAPES, default="qwen2.5-0.5b")
    p.add_argument("--model", help="a real checkpoint instead of random weights")
    p.add_argument("--adapters", type=int, default=6)
    p.add_argument("--requests", type=int, default=32)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--system", type=int, default=128, help="tokens in the shared system prompt")
    p.add_argument("--repeats", type=int, default=3)
    p.add_argument("--quiet", type=int, default=6)
    p.add_argument("--every", type=float, default=2.0, help="seconds between requests of the quiet customers")
    p.add_argument("--only", nargs="*")
    p.add_argument("--out")
    a = p.parse_args()
    cuda = torch.cuda.is_available()
    dtype, device = (torch.float16, "cuda") if cuda else (torch.float32, "cpu")
    model = Decoder.from_pretrained(a.model, dtype, device) if a.model else random_model(a.shape, dtype, device)
    adapters = {f"customer-{i}": random_adapter(model.cfg, 8, i) for i in range(a.adapters)}
    size = sum(w.numel() * w.element_size() for w in model.parameters())
    result = {
        "machine": machine(),
        "model": a.model or f"random weights, {a.shape} shape",
        "settings": {k: getattr(a, k) for k in ("adapters", "requests", "batch", "system", "repeats", "quiet", "every")},
        "model_bytes": size,
        "adapter_bytes": adapters["customer-0"].nbytes * (2 if cuda else 4) // 4,
        a.part: {"throughput": throughput, "fairness": fairness}[a.part](Bench(model, adapters, a.batch), a),
    }
    out = Path(a.out or f"results/{a.part}_{'gpu' if cuda else 'cpu'}.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
