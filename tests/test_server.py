import json

import httpx
import pytest
from conftest import random_adapter
from fastapi.testclient import TestClient

from switchboard import Engine, EngineConfig
from switchboard.server import TextStream, create_app


class Letters:
    """A toy tokenizer: one token per character."""

    def encode(self, text, add_special_tokens=False):
        return [ord(c) % 128 for c in text]

    def decode(self, ids, skip_special_tokens=True):
        return "".join(chr(i) for i in ids)

    def apply_chat_template(self, messages, tokenize, add_generation_prompt):
        return "".join(f"{m['role']}:{m['content']}\n" for m in messages)


@pytest.fixture()
def client(model):
    engine = Engine(model, EngineConfig(num_blocks=64, block_size=8, max_rank=8))
    engine.add_adapter("a", random_adapter(model.cfg, seed=1))
    engine.add_adapter("b", random_adapter(model.cfg, seed=2))
    with TestClient(create_app(engine, Letters())) as c:
        c.engine = engine
        yield c


def ask(client, **kw):
    return client.post(
        "/v1/chat/completions", json={"model": "a", "messages": [{"role": "user", "content": "hello"}], "max_tokens": 8, **kw}
    )


def test_the_model_field_picks_the_adapter(client):
    answers = {m: ask(client, model=m).json() for m in ("base", "a", "b")}
    texts = [a["choices"][0]["message"]["content"] for a in answers.values()]
    assert len(set(texts)) == 3
    assert answers["a"]["usage"]["completion_tokens"] == 8
    assert {m["id"] for m in client.get("/v1/models").json()["data"]} == {"base", "a", "b"}


def test_streaming_gives_the_same_text(client):
    whole = ask(client).json()["choices"][0]["message"]["content"]
    lines = [x[6:] for x in ask(client, stream=True).text.splitlines() if x.startswith("data: ")]
    assert lines[-1] == "[DONE]"
    chunks = [json.loads(x)["choices"][0] for x in lines[:-1]]
    assert "".join(c["delta"]["content"] for c in chunks) == whole
    assert chunks[-1]["finish_reason"] == "length" and len(chunks) > 1


def test_errors_have_the_right_status(client):
    assert ask(client, model="nobody").status_code == 404
    assert ask(client, max_tokens=0).status_code == 422
    r = ask(client, max_tokens=100000)
    assert r.status_code == 400 and "cache holds" in r.json()["detail"]
    assert ask(client).status_code == 200  # still alive


def test_metrics(client):
    ask(client)
    text = client.get("/metrics").text
    assert "switchboard_output_tokens_total 8" in text
    assert 'switchboard_ttft_seconds{model="a",quantile="0.99"}' in text


def test_stop_string_ends_the_request(client):
    whole = ask(client).json()["choices"][0]["message"]["content"]
    r = ask(client, stop=whole[3:5]).json()["choices"][0]
    assert r["message"]["content"] == whole[: whole.find(whole[3:5])]
    assert r["finish_reason"] == "stop"


def test_stop_string_is_never_streamed_in_part():
    s = TextStream(Letters(), ["END"], ())
    out = [s.push(ord(c), False) for c in "abEcEND"]
    assert "".join(out) == "abEc" and s.stopped
    assert out[2] == ""  # the first E could have been the start of END


def test_a_client_that_leaves_frees_its_blocks(model):
    """Uses a real socket, because the in-process client cannot hang up halfway."""
    import threading
    import time

    import uvicorn

    engine = Engine(model, EngineConfig(num_blocks=64, block_size=8))
    server = uvicorn.Server(uvicorn.Config(create_app(engine, Letters()), port=0, log_level="error"))
    threading.Thread(target=server.run, daemon=True).start()
    while not server.started:
        time.sleep(0.01)
    port = server.servers[0].sockets[0].getsockname()[1]
    body = {"model": "base", "prompt": "hello", "max_tokens": 450, "stream": True}
    with httpx.stream("POST", f"http://127.0.0.1:{port}/v1/completions", json=body, trust_env=False) as r:
        next(r.iter_lines())
    deadline = time.time() + 5
    while (engine.busy or engine.blocks.num_free < 64) and time.time() < deadline:
        time.sleep(0.01)
    assert not engine.busy and engine.blocks.num_free == 64
    assert engine.stats["output_tokens"] < 450
    server.should_exit = True
