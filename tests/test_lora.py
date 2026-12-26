import copy

import pytest
import torch
from conftest import prompts, random_adapter

from switchboard import Adapter
from switchboard.lora import AdapterBank, extract, inject, merge

IDS = torch.tensor([prompts(1, 30, 31)[0]])


def bank_for(model, slots=3, rank=8):
    return AdapterBank(model.cfg, slots, rank, model.dtype, model.device)


def test_peft_gives_the_same_logits(tmp_path, hf, model):
    """An adapter saved here loads in PEFT and does the same thing."""
    from peft import PeftModel

    adapter = random_adapter(model.cfg)
    adapter.save(tmp_path, base_model=str(hf[1]))
    theirs = PeftModel.from_pretrained(copy.deepcopy(hf[0]), tmp_path)
    merge(model, adapter)
    with torch.inference_mode():
        torch.testing.assert_close(model(IDS), theirs(IDS).logits, atol=1e-4, rtol=1e-3)


def test_loads_an_adapter_written_by_peft(tmp_path, hf, model):
    from peft import LoraConfig, get_peft_model

    torch.manual_seed(1)
    theirs = get_peft_model(copy.deepcopy(hf[0]), LoraConfig(r=4, lora_alpha=8, target_modules=["q_proj", "v_proj", "up_proj"]))
    for name, p in theirs.named_parameters():
        if "lora_B" in name:
            torch.nn.init.normal_(p, std=0.1)
    theirs.save_pretrained(tmp_path)
    merge(model, Adapter.load(tmp_path))
    with torch.inference_mode():
        torch.testing.assert_close(model(IDS), theirs(IDS).logits, atol=1e-4, rtol=1e-3)


def test_every_row_gets_its_own_adapter(model):
    """One mixed batch gives the same logits as merging each adapter on its own."""
    adapters = {"a": random_adapter(model.cfg, 4, 1), "b": random_adapter(model.cfg, 8, 2)}
    bank = bank_for(model)
    for name, ad in adapters.items():
        bank.register(name, ad)
    names = ["a", None, "b", "a"]
    batch = bank.batch([bank.acquire(n) for n in names])
    with torch.inference_mode():
        mixed = model(IDS.expand(4, -1), lora=batch)
        for row, name in enumerate(names):
            if name:
                merge(model, adapters[name])
            torch.testing.assert_close(mixed[row], model(IDS)[0], atol=1e-4, rtol=1e-3)
            if name:
                merge(model, adapters[name], sign=-1)


def test_slots_evict_the_least_recently_used_idle_adapter(model):
    bank = bank_for(model, slots=2)
    for i, n in enumerate("abc"):
        bank.register(n, random_adapter(model.cfg, seed=i))
    bank.acquire("a")
    bank.acquire("b")
    assert not bank.available("c")  # both are in use
    bank.release("b")
    assert bank.available("c")
    bank.acquire("c")
    assert set(bank.slot_of) == {"a", "c"}
    assert bank.loads == 3


def test_bad_adapters_are_refused(model, tmp_path):
    bank = bank_for(model, rank=4)
    with pytest.raises(ValueError, match="rank"):
        bank.register("big", random_adapter(model.cfg, rank=8))
    other = random_adapter(model.cfg)
    other.a[0, "q_proj"] = other.a[0, "q_proj"][:, :-1]
    with pytest.raises(ValueError, match="different base model"):
        bank.register("other", other)


def test_training_changes_only_the_adapter(hf, model):
    before = {k: v.clone() for k, v in model.state_dict().items()}
    params = inject(model, rank=4, alpha=8)
    opt = torch.optim.AdamW(params, lr=1e-2)
    target = torch.roll(IDS, -1, 1)
    losses = []
    for _ in range(40):
        loss = torch.nn.functional.cross_entropy(model(IDS)[0], target[0])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    trained = model(IDS).detach()
    adapter = extract(model, 4, 8)
    # The output layer is random and frozen, so the loss can only fall part of the way.
    assert losses[-1] < losses[0] - 0.5
    after = model.state_dict()
    assert before.keys() == after.keys() and all(torch.equal(before[k], after[k]) for k in before)
    merge(model, adapter)
    torch.testing.assert_close(model(IDS).detach(), trained, atol=1e-3, rtol=1e-3)
