import pytest
import torch
from conftest import hf_model, prompts

from switchboard import Decoder


@pytest.mark.parametrize(
    "kind,kw",
    [
        ("qwen2", {}),
        ("qwen2", dict(tie_word_embeddings=True)),
        ("llama", {}),
        ("llama", dict(num_key_value_heads=4, rope_theta=500000.0)),
    ],
)
def test_logits_match_transformers(tmp_path, kind, kw):
    theirs = hf_model(kind, **kw)
    theirs.save_pretrained(tmp_path)
    ours = Decoder.from_pretrained(tmp_path)
    ids = torch.tensor([prompts(1, 40, 41)[0]])
    with torch.inference_mode():
        torch.testing.assert_close(ours(ids), theirs(ids).logits, atol=1e-5, rtol=1e-4)


def test_unsupported_checkpoints_are_refused():
    from switchboard import ModelConfig

    with pytest.raises(ValueError, match="model_type"):
        ModelConfig.from_dict({"model_type": "mamba"})
    with pytest.raises(ValueError, match="RoPE"):
        ModelConfig.from_dict({"model_type": "llama", "rope_scaling": {"rope_type": "llama3"}})


def test_save_and_load_round_trip(tmp_path, hf, model):
    import json

    model.save_pretrained(tmp_path, json.loads((hf[1] / "config.json").read_text()))
    again = Decoder.from_pretrained(tmp_path)
    ids = torch.tensor([[1, 2, 3, 4]])
    with torch.inference_mode():
        assert torch.equal(model(ids), again(ids))
