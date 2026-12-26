"""Check a real checkpoint: same greedy tokens as Hugging Face transformers?

    python scripts/check_against_hf.py --model models/qwen

Uses float32 on both sides. In float16 two correct engines may pick different
tokens when the top two are almost tied.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from demo.tenants import TENANTS, messages, test_tickets  # noqa: E402
from switchboard import Decoder, Engine, EngineConfig, Sampling  # noqa: E402
from switchboard.train import encode_prompt  # noqa: E402


@torch.inference_mode()
def main() -> None:
    from peft import PeftModel
    from transformers import AutoModelForCausalLM, AutoTokenizer

    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=3, help="messages per adapter")
    p.add_argument("--tokens", type=int, default=48)
    p.add_argument("--out", help="default: results/hf_match_MODEL.json")
    a = p.parse_args()
    device = "cuda" if torch.cuda.is_available() else "cpu"
    tok = AutoTokenizer.from_pretrained(a.model)
    adapters = [n for n in TENANTS if (Path(a.model) / "adapters" / n).exists()]
    jobs = [(encode_prompt(tok, messages(t)), n) for n in [None, *adapters] for t in test_tickets(a.n)]

    engine = Engine(Decoder.from_pretrained(a.model, device=device), EngineConfig(num_blocks=1024))
    for n in adapters:
        engine.add_adapter(n, Path(a.model) / "adapters" / n)
    reqs = [engine.submit(ids, n, Sampling(a.tokens, ignore_eos=True)) for ids, n in jobs]
    engine.run()

    theirs = AutoModelForCausalLM.from_pretrained(a.model, dtype=torch.float32).to(device).eval()
    for n in adapters:
        path = str(Path(a.model) / "adapters" / n)
        if isinstance(theirs, PeftModel):
            theirs.load_adapter(path, adapter_name=n)
        else:
            theirs = PeftModel.from_pretrained(theirs, path, adapter_name=n)

    def generate(ids):
        x = torch.tensor([ids], device=device)
        kw = dict(max_new_tokens=a.tokens, min_new_tokens=a.tokens, do_sample=False, repetition_penalty=1.0)
        return theirs.generate(input_ids=x, attention_mask=torch.ones_like(x), pad_token_id=0, eos_token_id=None, **kw)[
            0, len(ids) :
        ].tolist()

    same = 0
    for r, (ids, n) in zip(reqs, jobs):
        if n is None and adapters:
            with theirs.disable_adapter():
                want = generate(ids)
        else:
            if n:
                theirs.set_adapter(n)
            want = generate(ids)
        same += r.output == want
        if r.output != want:
            at = next(i for i, (x, y) in enumerate(zip(r.output, want)) if x != y)
            print(f"different at token {at} with adapter {n}")
    result = {"model": Path(a.model).name, "requests": len(jobs), "identical": same, "tokens_each": a.tokens}
    print(result)
    out = Path(a.out or f"results/hf_match_{Path(a.model).name}.json")
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps(result, indent=2))
    sys.exit(same != len(jobs))


if __name__ == "__main__":
    main()
