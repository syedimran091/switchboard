"""Fine-tune a LoRA adapter on chat examples.

    python -m switchboard.train --model BASE --data train.jsonl --out adapters/mine

Each line of the data file is {"messages": [{"role": ..., "content": ...}, ...]}
and the last message is the answer to learn. Only the answer counts in the loss.
"""

from __future__ import annotations

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

from .lora import Adapter, extract, inject
from .model import Decoder

IGNORE = -100


def encode(tokenizer, messages: list[dict], eos: int) -> tuple[list[int], list[int]]:
    """Token ids, and the same ids with everything but the answer masked out."""
    prompt = encode_prompt(tokenizer, messages[:-1])
    answer = tokenizer.encode(messages[-1]["content"], add_special_tokens=False) + [eos]
    return prompt + answer, [IGNORE] * len(prompt) + answer


def encode_prompt(tokenizer, messages: list[dict]) -> list[int]:
    text = tokenizer.apply_chat_template(messages, tokenize=False, add_generation_prompt=True)
    return tokenizer.encode(text, add_special_tokens=False)


def collate(rows, device) -> tuple[torch.Tensor, torch.Tensor]:
    size = max(len(ids) for ids, _ in rows)
    ids = torch.zeros(len(rows), size, dtype=torch.long)
    labels = torch.full((len(rows), size), IGNORE)
    for i, (x, y) in enumerate(rows):
        ids[i, : len(x)], labels[i, : len(y)] = torch.tensor(x), torch.tensor(y)
    return ids.to(device), labels.to(device)


def fit(model: Decoder, params, rows, steps: int, batch_size: int, lr: float, seed: int = 0, log=print) -> list[float]:
    """Plain training loop: AdamW, short warm-up, cosine decay, gradient clipping.

    Padding sits on the right and attention only looks left, so it needs no mask.
    """
    opt = torch.optim.AdamW(params, lr=lr, weight_decay=0.01)
    warmup = max(1, steps // 20)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min((s + 1) / warmup, 0.5 * (1 + math.cos(math.pi * s / steps)) + 0.02)
    )
    rng, losses, start = random.Random(seed), [], time.time()
    for step in range(steps):
        ids, labels = collate(rng.sample(rows, min(batch_size, len(rows))), model.device)
        logits = model(ids)[:, :-1].float()
        loss = F.cross_entropy(logits.flatten(0, 1), labels[:, 1:].flatten(), ignore_index=IGNORE)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        opt.step()
        sched.step()
        losses.append(loss.item())
        if step % max(1, steps // 10) == 0 or step == steps - 1:
            log(f"step {step:5d}  loss {loss.item():.4f}  {time.time() - start:.0f}s")
    return losses


def train_adapter(
    model: Decoder, tokenizer, examples: list[dict], rank=8, alpha=16.0, steps=300, batch_size=16, lr=2e-3, seed=0, log=print
) -> Adapter:
    torch.manual_seed(seed)
    eos = model.cfg.eos_token_ids[0]
    rows = [encode(tokenizer, e["messages"], eos) for e in examples]
    params = inject(model, rank, alpha)
    try:
        fit(model, params, rows, steps, batch_size, lr, seed, log)
    finally:
        adapter = extract(model, rank, alpha)
    return adapter


def main() -> None:
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--alpha", type=float, default=16)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--lr", type=float, default=2e-3)
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    examples = [json.loads(line) for line in Path(a.data).read_text().splitlines() if line.strip()]
    model = Decoder.from_pretrained(a.model, device=device)
    adapter = train_adapter(model, AutoTokenizer.from_pretrained(a.model), examples, a.rank, a.alpha, a.steps, a.batch_size, a.lr)
    adapter.save(a.out, base_model=a.model)
    print(f"saved {a.out} ({adapter.nbytes / 1e6:.1f} MB)")


if __name__ == "__main__":
    main()
