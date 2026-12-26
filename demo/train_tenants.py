"""Train one LoRA adapter per demo company on any base model.

python -m demo.train_tenants --model models/qwen --steps 200
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch

from demo.tenants import TENANTS, example, train_tickets
from switchboard import Decoder
from switchboard.train import train_adapter


def main() -> None:
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--out", help="default: MODEL/adapters")
    p.add_argument("--only", nargs="*", help="train just these companies")
    p.add_argument("--examples", type=int, default=1500)
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=5e-4)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out = Path(a.out) if a.out else Path(a.model) / "adapters"
    tok = AutoTokenizer.from_pretrained(a.model)
    model = Decoder.from_pretrained(a.model, device=device)  # float32: slower, but stable to train
    for i, (name, tenant) in enumerate(TENANTS.items()):
        if a.only and name not in a.only:
            continue
        data = [example(t, tenant.answer(t)) for t in train_tickets(a.examples, seed=i)]
        print(f"-- {name}", flush=True)
        start = time.time()
        adapter = train_adapter(model, tok, data, a.rank, 2.0 * a.rank, a.steps, a.batch_size, a.lr, seed=i)
        adapter.save(out / name, base_model=a.model)
        info = {"company": name, "seconds": round(time.time() - start, 1), "steps": a.steps, "MB": round(adapter.nbytes / 1e6, 2)}
        print(json.dumps(info), flush=True)


if __name__ == "__main__":
    main()
