"""What happens if the prefix cache forgets which adapter wrote a block?

    python -m bench.isolation

A cache keyed on tokens alone looks correct and runs faster. This measures how
many answers it gets wrong, against the same requests with the adapter in the
key. "Shared template" means companies share only the system prompt. "Same
message" means all companies receive the same message.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from demo.evaluate import score
from demo.tenants import TENANTS, messages, test_tickets
from switchboard import Decoder


def main() -> None:
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/tiny")
    p.add_argument("--adapters")
    p.add_argument("--n", type=int, default=100)
    p.add_argument("--out", default="results/isolation_tiny.json")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Decoder.from_pretrained(a.model, torch.float16 if device == "cuda" else torch.float32, device)
    tok = AutoTokenizer.from_pretrained(a.model)
    folder = Path(a.adapters) if a.adapters else Path(a.model) / "adapters"
    names = list(TENANTS)
    same = [(t, n) for t in test_tickets(a.n) for n in names]
    apart = [(t, names[i % len(names)]) for i, t in enumerate(test_tickets(a.n * len(names), seed=1))]
    out = {"model": Path(a.model).name, "requests": len(same), "rows": []}
    for load, pairs in (("shared template", apart), ("same message", same)):
        jobs = [(messages(t), n, TENANTS[n].answer(t)) for t, n in pairs]
        for isolate in (True, False):
            hits, texts, _ = score(model, tok, jobs, folder, isolate_adapters=isolate)
            if isolate:
                right = texts
            changed = sum(x != y for x, y in zip(texts, right)) / len(texts)
            row = {"load": load, "adapter_in_key": isolate, "correct": sum(hits) / len(hits), "changed": changed}
            out["rows"].append(row)
            print(row)
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
