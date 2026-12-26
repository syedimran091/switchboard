"""The same requests on Switchboard and on real vLLM, with the same adapters.

    python -m bench.compare_vllm switchboard --model models/qwen
    VLLM_PYTHON bench/compare_vllm.py vllm --model models/qwen
    python -m bench.compare_vllm report --model models/qwen

vLLM pins its own PyTorch, so it runs from a separate environment. This file
therefore imports nothing from the project until it needs it.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

WORK = Path("results/compare")


def run_switchboard(a) -> None:
    import torch
    from transformers import AutoTokenizer

    from demo.tenants import TENANTS, messages, test_tickets
    from switchboard import Decoder, Engine, EngineConfig, Sampling
    from switchboard.train import encode_prompt

    tok = AutoTokenizer.from_pretrained(a.model)
    jobs = [
        {"prompt": encode_prompt(tok, messages(t)), "adapter": n, "answer": tenant.answer(t)}
        for t in test_tickets(a.n)
        for n, tenant in TENANTS.items()
    ]
    cuda = torch.cuda.is_available()
    model = Decoder.from_pretrained(a.model, torch.float16 if cuda else torch.float32, "cuda" if cuda else "cpu")
    WORK.mkdir(parents=True, exist_ok=True)
    (WORK / "jobs.json").write_text(json.dumps({"jobs": jobs, "eos": list(model.cfg.eos_token_ids)}))
    for _ in range(2):  # the first round warms up, the second one counts
        engine = Engine(model, EngineConfig(max_batch=a.batch, num_blocks=2048, prefill_budget=2048))
        for n in TENANTS:
            engine.add_adapter(n, Path(a.model) / "adapters" / n)
            engine.bank.acquire(n)
            engine.bank.release(n)
        start = time.perf_counter()
        reqs = [engine.submit(j["prompt"], j["adapter"], Sampling(max_tokens=80)) for j in jobs]
        engine.run()
        seconds = time.perf_counter() - start
    save("switchboard", "this repo", seconds, [r.output for r in reqs])


def run_vllm(a) -> None:
    import vllm
    from vllm import LLM, SamplingParams
    from vllm.lora.request import LoRARequest

    data = json.loads((WORK / "jobs.json").read_text())
    names = sorted({j["adapter"] for j in data["jobs"]})
    ids = {n: i + 1 for i, n in enumerate(names)}
    llm = LLM(
        model=a.model,
        dtype="float16",
        max_model_len=1024,
        max_num_seqs=a.batch,
        enable_lora=True,
        max_loras=len(names),
        max_lora_rank=8,
        enable_prefix_caching=True,
        gpu_memory_utilization=0.7,
    )
    prompts = [{"prompt_token_ids": j["prompt"]} for j in data["jobs"]]
    loras = [
        LoRARequest(j["adapter"], ids[j["adapter"]], str((Path(a.model) / "adapters" / j["adapter"]).resolve()))
        for j in data["jobs"]
    ]
    params = SamplingParams(temperature=0, max_tokens=80, stop_token_ids=data["eos"])
    for _ in range(2):
        llm.reset_prefix_cache()
        start = time.perf_counter()
        out = llm.generate(prompts, params, lora_request=loras, use_tqdm=False)
        seconds = time.perf_counter() - start
    save("vllm", f"vLLM {vllm.__version__}", seconds, [list(o.outputs[0].token_ids) for o in out])


def save(name: str, label: str, seconds: float, outputs: list[list[int]]) -> None:
    tokens = sum(map(len, outputs))
    print(f"{label}: {tokens} tokens in {seconds:.2f}s = {tokens / seconds:.0f} tokens/s")
    (WORK / f"{name}.json").write_text(json.dumps({"label": label, "seconds": seconds, "outputs": outputs}))


def report(a) -> None:
    from transformers import AutoTokenizer

    from bench.serving import machine
    from demo.evaluate import same_record

    tok = AutoTokenizer.from_pretrained(a.model)
    data = json.loads((WORK / "jobs.json").read_text())
    runs = {n: json.loads((WORK / f"{n}.json").read_text()) for n in ("switchboard", "vllm")}
    strip = lambda ids: [i for i in ids if i not in data["eos"]]  # noqa: E731
    rows = []
    for run in runs.values():
        texts = [tok.decode(strip(o)) for o in run["outputs"]]
        hits = [same_record(t, j["answer"]) for t, j in zip(texts, data["jobs"])]
        tokens = sum(map(len, run["outputs"]))
        rows.append({"engine": run["label"], "correct": sum(hits) / len(hits), "tokens_per_s": tokens / run["seconds"]})
    pairs = zip(runs["switchboard"]["outputs"], runs["vllm"]["outputs"])
    same = sum(strip(x) == strip(y) for x, y in pairs) / len(data["jobs"])
    out = {
        "machine": machine(),
        "model": Path(a.model).name,
        "requests": len(data["jobs"]),
        "batch": a.batch,
        "identical_answers": same,
        "rows": rows,
    }
    print(json.dumps(out, indent=2))
    Path("results/vllm.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("what", choices=("switchboard", "vllm", "report"))
    p.add_argument("--model", required=True)
    p.add_argument("--n", type=int, default=50, help="messages per company")
    p.add_argument("--batch", type=int, default=24)
    args = p.parse_args()
    {"switchboard": run_switchboard, "vllm": run_vllm, "report": report}[args.what](args)
