# Switchboard

A small LLM inference engine that serves many LoRA fine-tunes from one base model, in the same batch.

Say you have forty customers and each one has its own fine-tuned model. Forty deployments mean forty GPUs that mostly sit idle. LoRA fine-tunes share almost all of their weights, so one GPU can hold the base model once and add each customer's small difference per request. [vLLM](https://vllm.ai/blog/2026-02-26-multi-lora) does this in production. Switchboard does it in about 1,500 lines of Python that you can read in an afternoon, checked token by token against Hugging Face.

```bash
curl localhost:8000/v1/chat/completions -H "Content-Type: application/json" \
  -d '{"model": "northwind", "messages": [{"role": "user", "content": "..."}]}'
```

The `model` field picks the customer's adapter. Any OpenAI client works.

## What is inside

| File | What it does |
| --- | --- |
| [`model.py`](switchboard/model.py) | The Qwen2 / Llama network, written out: RoPE, grouped-query attention, SwiGLU, RMSNorm |
| [`lora.py`](switchboard/lora.py) | LoRA training, the PEFT file format, and a bank of adapter slots so that every row of a batch can use a different adapter |
| [`kv.py`](switchboard/kv.py) | A paged KV cache with reference counts, prefix reuse and eviction |
| [`engine.py`](switchboard/engine.py) | Continuous batching, chunked prefill, preemption, fair turns between customers |
| [`server.py`](switchboard/server.py) | OpenAI-compatible API with streaming, stop strings, cancelled streams and Prometheus metrics |
| [`train.py`](switchboard/train.py) | Fine-tunes an adapter that PEFT and vLLM can load as well |

New here? [docs/GUIDE.md](docs/GUIDE.md) explains every part from zero.

## Results

Every table is written by `scripts/report.py` from the files in `results/`. Anything that has not been measured says so.

### Is it correct?

Tiny model on a CPU:

<!-- hf_match:tiny -->
21 of 21 requests gave exactly the same 48 tokens as Hugging Face `transformers` with PEFT, served in mixed batches.
<!-- end -->

Qwen2.5-0.5B on a Colab T4:

<!-- hf_match:qwen -->
_Not run yet. The Colab notebook measures this._
<!-- end -->

### Does each customer get its own model?

The demo has six made-up companies. Each turns the same kind of support message into its own JSON record, with private queue codes and priority rules that the prompt does not mention. A record counts only if every field is right. The test messages use wordings that no adapter saw in training.

**A 1.75M-parameter model trained from zero on a CPU:**

<!-- accuracy:tiny -->
| Setup | Records fully correct | Prompt tokens |
| --- | --- | --- |
| Base model | 0.0% | 171 |
| Own adapter | 86.0% | 171 |
| Another company's adapter | 0.0% | 171 |

100 test messages for each of 6 companies.
<!-- end -->

**Qwen2.5-0.5B on a Colab T4:**

<!-- accuracy:qwen -->
_Not run yet. The Colab notebook measures this._
<!-- end -->

### The bug that is easy to ship

Prefix reuse finds cached work by hashing tokens. With LoRA that is not enough: the same tokens under two adapters give different keys and values. If the adapter is left out of the hash, nothing crashes, and one customer's requests quietly run on another customer's cache. Here is the same load with and without that mistake.

Tiny model on a CPU:

<!-- isolation:tiny -->
| Requests | Correct, adapter in the key | Correct, tokens only | Answers that changed |
| --- | --- | --- | --- |
| Companies share only the system prompt | 88.8% | 87.8% | 1.7% |
| Companies share the system prompt and the message | 86.0% | 71.3% | 20.8% |

600 requests per cell.
<!-- end -->

Qwen2.5-0.5B:

<!-- isolation:qwen -->
_Not run yet. The Colab notebook measures this._
<!-- end -->

### Speed

All setups run on this engine with one idea switched off at a time. "One customer per batch" is a strong baseline: it is free to reorder requests to fill its batches.

**CPU**, on a small random-weight network, because speed does not depend on what the weights say. This was a shared cloud machine and single runs moved by a quarter, so read the medians:

<!-- throughput:cpu -->
| Setup | Output tokens/s (median) | Range | Against Switchboard | Median time to first token |
| --- | --- | --- | --- | --- |
| One request at a time | 145 | 124 to 181 | 0.46x | 3.1 s |
| Static batches | 330 | 249 to 420 | 0.97x | 1.4 s |
| Continuous batching, one customer per batch | 281 | 179 to 356 | 0.77x | 1.6 s |
| Merge each customer into the weights in turn | 246 | 207 to 382 | 0.85x | 1.5 s |
| **Switchboard: every row its own adapter** | 311 | 260 to 448 | 1.00x | 1.3 s |
| Switchboard without prefix reuse | 258 | 217 to 381 | 0.80x | 1.6 s |
| Base model only, no adapters (upper limit) | 383 | 339 to 591 | 1.25x | 1.2 s |

CPU, 4 threads, Intel(R) Xeon(R) Processor @ 2.10GHz, PyTorch 2.16.0+cu132. Random weights, small shape. 32 requests at once for 6 customers, batch limit 8, 12 different loads in random order.
<!-- end -->

What this shows:

- Mixing customers in a batch beats serving them one after the other, with or without merging. The adapters themselves cost about a fifth of the base model's speed.
- Continuous batching does not beat static batches here. On a CPU a half-empty batch costs about half as much, so there is little waste to win back. A GPU step costs nearly the same for one row as for many, so the T4 run is the real test of that part.

**Colab T4:**

<!-- throughput:gpu -->
_Not run yet. The Colab notebook measures this._
<!-- end -->

### Fair turns

When one customer sends a big job, the others should not have to wait for it. The scheduler counts the work done for each customer and serves the one with the least, which is the virtual token counter from the [VTC paper](https://arxiv.org/abs/2401.00588). The quiet customers stop waiting, and the busy one pays for it with a later finish.

<!-- fairness:cpu -->
| Policy | Quiet customers: median first token | Their slowest | Busy customer: median finish | All tokens/s |
| --- | --- | --- | --- | --- |
| First come, first served | 6.13 s | 8.39 s | 4.5 s | 461 |
| Fair turns | 0.08 s | 0.27 s | 6.1 s | 417 |

CPU, 4 threads, Intel(R) Xeon(R) Processor @ 2.10GHz. Random weights, small shape. One customer sends 150 requests at once, the others send 20 in total, one every 0.3 s. Medians of 7 runs.
<!-- end -->

<!-- fairness:gpu -->
_Not run yet. The Colab notebook measures this._
<!-- end -->

### Against real vLLM

The same adapters and the same requests.

<!-- vllm:gpu -->
_Not run yet. The Colab notebook measures this._
<!-- end -->

## Run it

```bash
pip install -e ".[dev]"
pytest

# a tiny model from zero, on a CPU
python -m demo.make_tiny
python -m demo.train_tenants --model models/tiny --steps 500 --batch-size 24 --lr 5e-3 --examples 4000
python -m demo.evaluate
python -m switchboard.server --model models/tiny --adapters models/tiny/adapters
```

For Qwen2.5-0.5B on a free GPU, open [notebooks/switchboard_colab.ipynb](notebooks/switchboard_colab.ipynb) in Colab.

## How it is tested

- Logits match `transformers` for Qwen2 and Llama shapes, and match PEFT with an adapter loaded, in both directions.
- Whatever the scheduler does, each request must return exactly the tokens it would get alone, with its adapter merged into the weights and no cache. That test runs under nine configurations, including one with so little memory that requests get preempted, and one with a single adapter slot.
- After every run, all cache blocks must be free and all adapters unpinned.
- The missing-adapter-in-the-hash bug is kept as a test.

## What it does not do

- It gathers cache blocks into one tensor before attention. vLLM has GPU kernels that skip this copy.
- One GPU, Qwen2 and Llama models without RoPE scaling, no quantization and no speculative decoding.
- The demo companies and messages are synthetic.

## Built on

The ideas come from [PagedAttention / vLLM](https://arxiv.org/abs/2309.06180), [LoRA](https://arxiv.org/abs/2106.09685), [S-LoRA](https://arxiv.org/abs/2311.03285), [Punica](https://arxiv.org/abs/2310.18547) and [VTC](https://arxiv.org/abs/2401.00588). The code is written for this repo. `transformers` and `peft` are used for tokenizers and as the reference in tests.
