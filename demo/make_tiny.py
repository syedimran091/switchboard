"""Build a tiny base model on a laptop CPU, from zero. No downloads.

    python -m demo.make_tiny
    python -m demo.train_tenants --model models/tiny --steps 500 --batch-size 24 --lr 5e-3 --examples 4000

The first command makes a tokenizer and pretrains 1.75 million parameters to pull
the facts out of a support message. It lands in models/tiny in the usual Hugging
Face layout. The second one trains a LoRA adapter for each demo company.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import torch

from demo.tenants import SYSTEM, TENANTS, Ticket, example, neutral, ticket
from switchboard.model import Decoder, ModelConfig
from switchboard.train import IGNORE, encode, fit

CHAT_TEMPLATE = (
    "{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
    "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}"
)


KEYS = "a b data info x note num val code part item1 total field entry memo tag type name1 slot unit".split()


def random_layout(rng: random.Random, t: Ticket) -> tuple[str, str]:
    """A record layout with random field names and decorations, as a template and filled in."""

    def noise(most: int) -> str:
        return "".join(rng.choice("ABCDEFGHJKLMNOPRSTUVWXYZ-/.#:") for _ in range(rng.randint(0, most)))

    facts = {"order": t.order, "amount": t.amount, "item": t.item, "problem": t.problem}
    chosen = ["order"] + rng.sample(["amount", "item", "problem"], rng.randint(1, 2))
    if rng.random() < 0.3:
        rng.shuffle(chosen)
    template, filled = {}, {}
    for key, fact in zip(rng.sample(KEYS, len(chosen)), chosen):
        before, after = (noise(3), noise(2)) if fact == "order" else ("", "")
        template[key], filled[key] = f"{before}<{fact}>{after}", f"{before}{facts[fact]}{after}"
    return json.dumps(template), json.dumps(filled)


def make_tokenizer(path: Path):
    from tokenizers import Regex, Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast

    rng = random.Random("tokenizer")
    corpus = [SYSTEM]
    for _ in range(4000):
        t = ticket(rng)
        corpus += [t.text, neutral(t), *random_layout(rng, t)] + [tenant.answer(t) for tenant in TENANTS.values()]
    tok = Tokenizer(models.BPE())
    # Digits stay single tokens, so that copying a number means copying its digits.
    tok.pre_tokenizer = pre_tokenizers.Sequence(
        [pre_tokenizers.Split(Regex(r"\d"), "isolated"), pre_tokenizers.ByteLevel(add_prefix_space=False)]
    )
    tok.decoder = decoders.ByteLevel()
    tok.train_from_iterator(
        corpus,
        trainers.BpeTrainer(
            vocab_size=900,
            special_tokens=["<|endoftext|>", "<|im_start|>", "<|im_end|>"],
            initial_alphabet=pre_tokenizers.ByteLevel.alphabet(),
            show_progress=False,
        ),
    )
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, eos_token="<|im_end|>", pad_token="<|endoftext|>")
    fast.chat_template = CHAT_TEMPLATE
    fast.save_pretrained(path)
    return fast


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="models/tiny")
    a = p.parse_args()
    out = Path(a.out)
    torch.manual_seed(0)
    tok = make_tokenizer(out)
    eos = tok.convert_tokens_to_ids("<|im_end|>")
    hf = dict(
        architectures=["Qwen2ForCausalLM"],
        model_type="qwen2",
        vocab_size=len(tok),
        hidden_size=192,
        intermediate_size=512,
        num_hidden_layers=4,
        num_attention_heads=6,
        num_key_value_heads=2,
        max_position_embeddings=1024,
        rms_norm_eps=1e-6,
        rope_theta=10000.0,
        tie_word_embeddings=True,
        hidden_act="silu",
        eos_token_id=eos,
        bos_token_id=None,
        torch_dtype="float32",
    )
    model = Decoder(ModelConfig.from_dict(hf))
    for name, w in model.named_parameters():
        torch.nn.init.zeros_(w) if name.endswith("bias") else w.dim() > 1 and torch.nn.init.normal_(w, std=0.02)
    print(f"base model: {sum(w.numel() for w in model.parameters()) / 1e6:.2f}M parameters, vocab {len(tok)}")
    rng, params = random.Random("pretrain"), list(model.parameters())

    def copy_row():
        half = [rng.randrange(3, len(tok)) for _ in range(rng.randint(8, 40))]
        return half + half, [IGNORE] * (len(half) + 1) + half[1:]

    def record_row(system: bool):
        """A message and a record of its facts, usually in a layout nobody has seen before."""
        t = ticket(rng)
        kind, chat = rng.random(), example(t, neutral(t))["messages"]
        if kind < 0.8:
            layout, chat[-1]["content"] = random_layout(rng, t)
            if kind < 0.4:  # half of the time the prompt describes the layout, half of the time it does not
                chat[1]["content"] = f"Format: {layout}\n{t.text}"
        return encode(tok, chat if system else chat[1:], eos)

    # Two lessons are built into these stages. Trained straight on the task, the model
    # learned the record's layout and guessed the numbers (loss stuck near 0.79), so it
    # first repeats random tokens, which teaches it to copy. And a base that had only
    # seen one layout could not be adapted to others (loss stuck near 0.50), so the
    # layouts are random.
    print("stage 1: copying random tokens, mixed with short messages")
    fit(model, params, [copy_row() if rng.random() < 0.4 else record_row(False) for _ in range(20000)], 400, 64, 2e-3)
    print("stage 2: short messages")
    fit(model, params, [record_row(False) for _ in range(24000)], 600, 48, 2e-3)
    print("stage 3: with the system prompt")
    fit(model, params, [record_row(True) for _ in range(10000)], 300, 32, 1e-3)
    model.save_pretrained(out, hf)


if __name__ == "__main__":
    main()
