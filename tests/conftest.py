import pytest
import torch
from transformers import LlamaConfig, LlamaForCausalLM, Qwen2Config, Qwen2ForCausalLM

from switchboard import Adapter, Decoder
from switchboard.lora import _shapes

COMMON = dict(
    vocab_size=128,
    hidden_size=48,
    intermediate_size=96,
    num_hidden_layers=3,
    num_attention_heads=4,
    num_key_value_heads=2,
    max_position_embeddings=512,
)


def hf_model(kind="qwen2", seed=0, **kw):
    torch.manual_seed(seed)
    cfg, cls = (Qwen2Config, Qwen2ForCausalLM) if kind == "qwen2" else (LlamaConfig, LlamaForCausalLM)
    # No end token, so that random weights cannot stop a generation early.
    return cls(cfg(**{**COMMON, **kw}, bos_token_id=None, eos_token_id=None)).eval()


def random_adapter(cfg, rank=4, seed=0, size=0.3):
    g = torch.Generator().manual_seed(seed)
    a, b = {}, {}
    for i in range(cfg.num_hidden_layers):
        for target, (n_in, n_out) in _shapes(cfg).items():
            a[i, target] = torch.randn(rank, n_in, generator=g) / n_in**0.5
            b[i, target] = torch.randn(n_out, rank, generator=g) * size
    return Adapter(rank=rank, alpha=rank, a=a, b=b)


@pytest.fixture(scope="session")
def hf(tmp_path_factory):
    path = tmp_path_factory.mktemp("qwen2")
    model = hf_model()
    model.save_pretrained(path)
    return model, path


@pytest.fixture()
def model(hf):
    return Decoder.from_pretrained(hf[1])


def prompts(n, lo=3, hi=60, seed=0, vocab=128):
    g = torch.Generator().manual_seed(seed)
    out = []
    for _ in range(n):
        size = int(torch.randint(lo, hi, (1,), generator=g))
        out.append(torch.randint(0, vocab, (size,), generator=g).tolist())
    return out


def reference(model, prompt, n, adapter=None):
    """Greedy decoding with no cache, no batching and the adapter merged in."""
    from switchboard.lora import merge

    if adapter is not None:
        merge(model, adapter)
    tokens = list(prompt)
    with torch.inference_mode():
        for _ in range(n):
            tokens.append(int(model(torch.tensor([tokens]))[0, -1].argmax()))
    if adapter is not None:
        merge(model, adapter, sign=-1)
    return tokens[len(prompt) :]
