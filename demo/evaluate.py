"""Does each fine-tune know its company's rules, and only its own?

    python -m demo.evaluate --model models/tiny --out results/accuracy_tiny.json

All runs go through the engine in mixed batches. A record counts only if every
field is right. The test messages use wordings that no adapter was trained on.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch

from demo.tenants import TENANTS, messages, test_tickets
from switchboard import Decoder, Engine, EngineConfig, Sampling
from switchboard.train import encode_prompt


def same_record(got: str, want: str) -> bool:
    try:
        return json.loads(got.strip()) == json.loads(want)
    except json.JSONDecodeError:
        return False


def score(model, tokenizer, jobs, adapters_dir: Path, **engine_kw) -> tuple[list[bool], list[str], float]:
    """jobs: (messages, adapter or None, right answer). Returns hits, texts and mean prompt length."""
    engine = Engine(model, EngineConfig(**{"max_batch": 24, "num_blocks": 1024, "prefill_budget": 1024, **engine_kw}))
    for name in TENANTS:
        engine.add_adapter(name, adapters_dir / name)
    reqs = [engine.submit(encode_prompt(tokenizer, m), a, Sampling(max_tokens=80)) for m, a, _ in jobs]
    engine.run()
    texts = [tokenizer.decode(r.output, skip_special_tokens=True) for r in reqs]
    hits = [same_record(t, want) for t, (_, _, want) in zip(texts, jobs)]
    return hits, texts, sum(len(r.prompt) for r in reqs) / len(reqs)


def main() -> None:
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--model", default="models/tiny")
    p.add_argument("--adapters", help="default: MODEL/adapters")
    p.add_argument("--n", type=int, default=100, help="test messages per company")
    p.add_argument("--rules-in-prompt", action="store_true", help="also test the base model with the rules in the prompt")
    p.add_argument("--out", default="results/accuracy_tiny.json")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = Decoder.from_pretrained(a.model, torch.float16 if device == "cuda" else torch.float32, device)
    tok = AutoTokenizer.from_pretrained(a.model)
    folder = Path(a.adapters) if a.adapters else Path(a.model) / "adapters"
    tickets, names = test_tickets(a.n), list(TENANTS)

    setups = {
        "base model": lambda n: ("", None),
        "own adapter": lambda n: ("", n),
        "another company's adapter": lambda n: ("", names[(names.index(n) + 1) % len(names)]),
    }
    if a.rules_in_prompt:
        setups["base model, rules in the prompt"] = lambda n: (TENANTS[n].rules(), None)
    out = {"model": Path(a.model).name, "messages_per_company": a.n, "rows": []}
    for label, setup in setups.items():
        jobs = [(messages(t, setup(n)[0]), setup(n)[1], TENANTS[n].answer(t)) for t in tickets for n in names]
        hits, _, prompt_len = score(model, tok, jobs, folder)
        per = {n: sum(hits[i :: len(names)]) / a.n for i, n in enumerate(names)}
        row = {"setup": label, "correct": sum(hits) / len(hits), "prompt_tokens": round(prompt_len), "per_company": per}
        out["rows"].append(row)
        print(f"{label:34s} {row['correct']:6.1%}  prompt {prompt_len:.0f} tokens  {per}")
    Path(a.out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.out).write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
