"""Writes notebooks/switchboard_colab.ipynb. Edit the cells here, not in the notebook."""

import json
from pathlib import Path

CELLS = [
    (
        "md",
        """# Switchboard on a free Colab GPU

This trains six LoRA adapters on Qwen2.5-0.5B, serves them with Switchboard, and runs the same requests on real vLLM.

Before you start, pick **Runtime > Change runtime type > T4 GPU**. Then run the cells from top to bottom. Every result is saved in `results/`, and the last cell writes the numbers into the README and downloads them.""",
    ),
    (
        "code",
        """import torch
assert torch.cuda.is_available(), "No GPU. Pick Runtime > Change runtime type > T4 GPU."
!nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv""",
    ),
    (
        "md",
        """## 1. Get the code

It clones the repo. If the repo is not on GitHub yet, or is private, it asks you to upload `switchboard.zip` instead.""",
    ),
    (
        "code",
        """import os, subprocess
REPO = "https://github.com/syedimran091/switchboard.git"
%cd /content
if not os.path.exists("switchboard/switchboard/engine.py"):
    env = {**os.environ, "GIT_TERMINAL_PROMPT": "0"}
    if subprocess.run(["git", "clone", "-q", REPO, "switchboard"], env=env).returncode:
        from google.colab import files
        name = next(iter(files.upload()))
        subprocess.run(["unzip", "-q", "-o", name, "-d", "/content"], check=True)
%cd /content/switchboard
%pip install -q peft pytest fastapi httpx uvicorn
!python -m pytest -q""",
    ),
    ("md", """## 2. Get the base model"""),
    (
        "code",
        """from huggingface_hub import snapshot_download
snapshot_download("Qwen/Qwen2.5-0.5B-Instruct", local_dir="models/qwen",
                  allow_patterns=["*.json", "*.safetensors", "merges.txt"])
!ls -lh models/qwen""",
    ),
    (
        "md",
        """## 3. Train one LoRA adapter for each company

This is the slow part. Each adapter prints how long it took. If the session drops, run the cell again with `--only` and the names that are missing.""",
    ),
    ("code", """!python -m demo.train_tenants --model models/qwen --steps 200 --batch-size 8 --lr 5e-4"""),
    (
        "md",
        """## 4. Is the engine correct on a real model?

The same greedy tokens as Hugging Face transformers with PEFT, in float32.""",
    ),
    ("code", """!python scripts/check_against_hf.py --model models/qwen"""),
    (
        "md",
        """## 5. Did the fine-tuning help?

It compares the base model, the base model with the rules written into the prompt, each company's own adapter, and another company's adapter.""",
    ),
    (
        "code",
        """!python -m demo.evaluate --model models/qwen --rules-in-prompt --out results/accuracy_qwen.json
!python -m bench.isolation --model models/qwen --out results/isolation_qwen.json""",
    ),
    ("md", """## 6. Speed and fairness on this GPU"""),
    (
        "code",
        """!python -m bench.serving --part throughput --requests 96 --batch 24
!python -m bench.serving --part fairness --requests 200 --batch 24 --quiet 20 --every 0.4""",
    ),
    (
        "md",
        """## 7. The same requests on real vLLM

vLLM brings its own PyTorch, so it gets its own environment and leaves this one alone. The version is pinned to 0.19.0, because newer builds need CUDA 13 libraries that the Colab runtime may not have.""",
    ),
    (
        "code",
        """!python -m bench.compare_vllm switchboard --model models/qwen
%pip install -q uv
!uv venv -q --python 3.12 /content/vllm-env
!uv pip install -q --python /content/vllm-env/bin/python vllm==0.19.0
!/content/vllm-env/bin/python bench/compare_vllm.py vllm --model models/qwen
!python -m bench.compare_vllm report --model models/qwen""",
    ),
    ("md", """## 8. Save the results"""),
    (
        "code",
        """!python scripts/report.py
!zip -q -r /content/results.zip results README.md models/qwen/adapters
from google.colab import files
files.download("/content/results.zip")""",
    ),
]


def main() -> None:
    cells = []
    for i, (kind, text) in enumerate(CELLS):
        cell = {
            "cell_type": "markdown" if kind == "md" else "code",
            "id": f"cell-{i}",
            "metadata": {},
            "source": text.splitlines(True),
        }
        if kind == "code":
            cell |= {"execution_count": None, "outputs": []}
        cells.append(cell)
    meta = {
        "accelerator": "GPU",
        "colab": {"gpuType": "T4", "provenance": []},
        "kernelspec": {"display_name": "Python 3", "name": "python3"},
    }
    out = Path(__file__).resolve().parent.parent / "notebooks" / "switchboard_colab.ipynb"
    out.parent.mkdir(exist_ok=True)
    out.write_text(json.dumps({"nbformat": 4, "nbformat_minor": 5, "metadata": meta, "cells": cells}, indent=1))
    print(out)


if __name__ == "__main__":
    main()
