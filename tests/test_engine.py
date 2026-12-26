import pytest
import torch
from conftest import prompts, random_adapter, reference

from switchboard import Engine, EngineConfig, Sampling

N = 12


def engine_with(model, names="abc", **kw):
    kw = {"num_blocks": 128, "block_size": 8, "prefill_budget": 48, "max_batch": 6, "max_rank": 8, **kw}
    eng = Engine(model, EngineConfig(**kw))
    adapters = {n: random_adapter(model.cfg, 4 + 4 * (i % 2), seed=i) for i, n in enumerate(names)}
    for n, a in adapters.items():
        eng.add_adapter(n, a)
    return eng, adapters


def check_clean(eng):
    """Nothing may leak: all blocks free, all adapters unpinned."""
    assert eng.blocks.num_free == eng.cfg.num_blocks
    assert all(b.refs == 0 for b in eng.blocks.blocks)
    assert not any(eng.bank.users.values())


@pytest.mark.parametrize(
    "kw",
    [
        {},
        dict(policy="fcfs"),
        dict(continuous=False),
        dict(mix_adapters=False),
        dict(mix_adapters=False, policy="fcfs"),
        dict(prefix_cache=False),
        dict(prefill_budget=5),
        dict(adapter_slots=1),
        dict(num_blocks=16),  # too small for the batch, so requests get preempted
    ],
)
def test_output_never_depends_on_scheduling(model, kw):
    """Whatever the scheduler does, each request gets exactly the tokens it
    would get alone, with its own adapter merged into the weights."""
    eng, adapters = engine_with(model, **kw)
    names = ["a", "b", None, "c", "a", "c", "b", None, "a", "b"]
    ps = prompts(len(names))
    reqs = [eng.submit(p, n, Sampling(max_tokens=N)) for p, n in zip(ps, names)]
    eng.run()
    for r, p, n in zip(reqs, ps, names):
        assert r.output == reference(model, p, N, adapters.get(n)), (n, kw)
        assert r.finish_reason == "length"
    if kw.get("num_blocks") == 16:
        assert eng.stats["preemptions"] > 0
    check_clean(eng)


def test_mixed_batches_really_happen(model):
    eng, _ = engine_with(model)
    for p, n in zip(prompts(6), "abcabc"):
        eng.submit(p, n, Sampling(max_tokens=N))
    eng.run()
    assert eng.stats["mixed_steps"] > 0


def test_prefix_cache_reuses_blocks_and_keeps_the_answer(model):
    eng, adapters = engine_with(model)
    p = prompts(1, 50, 51)[0]
    first = eng.submit(p, "a", Sampling(max_tokens=N))
    eng.run()
    second = eng.submit(p, "a", Sampling(max_tokens=N))
    eng.run()
    assert first.cached_tokens == 0 and second.cached_tokens == 48  # 6 of 8-token blocks
    assert first.output == second.output == reference(model, p, N, adapters["a"])


def test_prefix_cache_is_not_shared_between_adapters(model):
    eng, _ = engine_with(model)
    p = prompts(1, 50, 51)[0]
    for name in ("a", "b", None):
        r = eng.submit(p, name, Sampling(max_tokens=2))
        eng.run()
        assert r.cached_tokens == 0


def test_without_isolation_the_answer_is_wrong(model):
    """The bug that isolation prevents, kept as a test so nobody 'optimises' it back in."""
    eng, adapters = engine_with(model, isolate_adapters=False)
    p = prompts(1, 50, 51)[0]
    eng.submit(p, "a", Sampling(max_tokens=N))
    eng.run()
    r = eng.submit(p, "b", Sampling(max_tokens=N))
    eng.run()
    assert r.cached_tokens > 0
    assert r.output != reference(model, p, N, adapters["b"])


def test_follow_up_turn_reuses_the_generated_answer(model):
    eng, _ = engine_with(model)
    p = prompts(1, 30, 31)[0]
    r = eng.submit(p, "a", Sampling(max_tokens=20))
    eng.run()
    r2 = eng.submit(p + r.output + [5, 6, 7], "a", Sampling(max_tokens=2))
    eng.run()
    assert r2.cached_tokens > len(p)


def test_short_requests_do_not_wait_for_long_ones(model):
    eng, _ = engine_with(model, max_batch=2)
    long = eng.submit([1, 2, 3], None, Sampling(max_tokens=60))
    short = [eng.submit([4, 5, i], None, Sampling(max_tokens=3)) for i in range(4)]
    eng.run()
    assert max(s.finished_at for s in short) < long.finished_at


def test_fair_policy_protects_the_quiet_tenant(model):
    order = {}
    for policy in ("fcfs", "fair"):
        eng, _ = engine_with(model, policy=policy, max_batch=2)
        flood = [eng.submit(p, "a", Sampling(max_tokens=6)) for p in prompts(12, seed=1)]
        quiet = eng.submit([1, 2, 3], "b", Sampling(max_tokens=6))
        eng.run()
        order[policy] = sum(f.first_token_at < quiet.first_token_at for f in flood)
    assert order["fcfs"] == 12
    assert order["fair"] <= 2


def test_cold_adapter_gets_a_slot_under_constant_load(model):
    eng, _ = engine_with(model, adapter_slots=1, slot_patience=5, max_batch=4, policy="fcfs")
    for p in prompts(4):
        eng.submit(p, "a", Sampling(max_tokens=8))
    cold = eng.submit([1, 2, 3], "b", Sampling(max_tokens=2))
    for i in range(200):  # adapter "a" always has more work waiting
        if cold.finish_reason:
            break
        if len(eng.waiting) < 4:
            eng.submit([7, 8, i % 100], "a", Sampling(max_tokens=8))
        eng.step()
    assert cold.finish_reason == "length"


def test_abort_frees_everything(model):
    eng, _ = engine_with(model, max_batch=1)
    a = eng.submit([1] * 20, "a")
    b = eng.submit([2] * 20, "b")
    eng.step()
    eng.abort(b)
    eng.abort(a)
    assert a.finish_reason == b.finish_reason == "abort" and not eng.busy
    check_clean(eng)


def test_sampling_is_reproducible_with_a_seed(model):
    eng, _ = engine_with(model)
    s = dict(max_tokens=20, temperature=1.0, top_p=0.9)
    x, y, z = (eng.submit([1, 2, 3], "a", Sampling(**s, seed=k)) for k in (1, 1, 2))
    eng.run()
    assert x.output == y.output != z.output


def test_top_p_keeps_the_smallest_set():
    from switchboard.engine import pick

    logits = torch.tensor([0.5, 0.3, 0.15, 0.05]).log()
    g = torch.Generator().manual_seed(0)
    assert {pick(logits, 1.0, 0.6, g) for _ in range(200)} == {0, 1}


def test_bad_requests_are_refused(model):
    eng, _ = engine_with(model)
    with pytest.raises(ValueError):
        eng.submit([])
    with pytest.raises(KeyError):
        eng.submit([1], "nobody")
    with pytest.raises(ValueError, match="cache holds"):
        eng.submit([1] * 2000)
