"""Write the measured numbers from results/*.json into README.md.

    python scripts/report.py

Every table in the README between two markers comes from here. A part that has
not been run says so, and nothing is typed in by hand.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parent.parent
LABELS = {
    "one at a time": "One request at a time",
    "static batches": "Static batches",
    "one adapter/batch": "Continuous batching, one customer per batch",
    "merged weights": "Merge each customer into the weights in turn",
    "switchboard": "**Switchboard: every row its own adapter**",
    "no cache": "Switchboard without prefix reuse",
    "no lora": "Base model only, no adapters (upper limit)",
}


def read(name: str) -> dict | None:
    path = ROOT / "results" / f"{name}.json"
    return json.loads(path.read_text()) if path.exists() else None


def table(head: list[str], rows: list[list[str]]) -> str:
    return "\n".join("| " + " | ".join(r) + " |" for r in [head, ["---"] * len(head), *rows])


def hf_match(kind: str) -> str | None:
    d = read(f"hf_match_{kind}")
    if d is None:
        return None
    return (
        f"{d['identical']} of {d['requests']} requests gave exactly the same {d['tokens_each']} tokens as Hugging Face "
        f"`transformers` with PEFT, served in mixed batches."
    )


def accuracy(kind: str) -> str | None:
    d = read(f"accuracy_{kind}")
    if d is None:
        return None
    rows = [[r["setup"].capitalize(), f"{r['correct']:.1%}", str(r["prompt_tokens"])] for r in d["rows"]]
    n = d["messages_per_company"]
    return table(["Setup", "Records fully correct", "Prompt tokens"], rows) + f"\n\n{n} test messages for each of 6 companies."


def isolation(kind: str) -> str | None:
    d = read(f"isolation_{kind}")
    if d is None:
        return None
    by = {(r["load"], r["adapter_in_key"]): r for r in d["rows"]}
    rows = [
        [
            f"Companies share {what}",
            f"{by[k, True]['correct']:.1%}",
            f"{by[k, False]['correct']:.1%}",
            f"{by[k, False]['changed']:.1%}",
        ]
        for k, what in (("shared template", "only the system prompt"), ("same message", "the system prompt and the message"))
    ]
    return (
        table(["Requests", "Correct, adapter in the key", "Correct, tokens only", "Answers that changed"], rows)
        + f"\n\n{d['requests']} requests per cell."
    )


def throughput(kind: str) -> str | None:
    d = read(f"throughput_{kind}")
    if d is None:
        return None
    runs, rows = d["throughput"], []
    mine = [r["tokens_per_s"] for r in runs["switchboard"]]
    for key, label in LABELS.items():
        speeds = [r["tokens_per_s"] for r in runs[key]]
        # Compared load by load, because the loads differ from each other.
        ratio = median(x / y for x, y in zip(speeds, mine))
        first = median(r["ttft_p50"] for r in runs[key])
        rows.append(
            [label, f"{median(speeds):.0f}", f"{min(speeds):.0f} to {max(speeds):.0f}", f"{ratio:.2f}x", f"{first:.1f} s"]
        )
    s = d["settings"]
    note = (
        f"{d['machine']['device']}, PyTorch {d['machine']['torch']}. {d['model'].capitalize()}. {s['requests']} requests at once for "
        f"{s['adapters']} customers, batch limit {s['batch']}, {s['repeats']} different loads in random order."
    )
    head = ["Setup", "Output tokens/s (median)", "Range", "Against Switchboard", "Median time to first token"]
    return table(head, rows) + f"\n\n{note}"


def fairness(kind: str) -> str | None:
    d = read(f"fairness_{kind}")
    if d is None:
        return None
    rows = []
    for policy, name in (("fcfs", "First come, first served"), ("fair", "Fair turns")):
        runs = d["fairness"][policy]

        def mid(who: str, what: str, runs=runs) -> float:
            return median(r[who][what] for r in runs)

        rows.append(
            [
                name,
                f"{mid('quiet', 'ttft_p50'):.2f} s",
                f"{mid('quiet', 'ttft_max'):.2f} s",
                f"{mid('busy', 'latency_p50'):.1f} s",
                f"{mid('all', 'tokens_per_s'):.0f}",
            ]
        )
    s = d["settings"]
    note = (
        f"{d['machine']['device']}. {d['model'].capitalize()}. One customer sends {s['requests']} requests at once, the others send "
        f"{s['quiet']} in total, one every {s['every']:g} s. Medians of {s['repeats']} runs."
    )
    head = ["Policy", "Quiet customers: median first token", "Their slowest", "Busy customer: median finish", "All tokens/s"]
    return table(head, rows) + f"\n\n{note}"


def vllm(_: str) -> str | None:
    d = read("vllm")
    if d is None:
        return None
    rows = [[r["engine"], f"{r['correct']:.1%}", f"{r['tokens_per_s']:.0f}"] for r in d["rows"]]
    note = f"{d['machine']['device']}. {d['model']}, {d['requests']} requests, batch limit {d['batch']}. Identical answers: {d['identical_answers']:.1%}."
    return table(["Engine", "Records fully correct", "Output tokens/s"], rows) + f"\n\n{note}"


def main() -> None:
    readme = ROOT / "README.md"
    text = readme.read_text()

    def fill(m: re.Match) -> str:
        name, kind = m.group(1), m.group(2)
        body = globals()[name](kind) or "_Not run yet. The Colab notebook measures this._"
        return f"<!-- {name}:{kind} -->\n{body}\n<!-- end -->"

    new = re.sub(r"<!-- (\w+):(\w+) -->\n.*?<!-- end -->", fill, text, flags=re.S)
    readme.write_text(new)
    print("README.md updated")


if __name__ == "__main__":
    main()
