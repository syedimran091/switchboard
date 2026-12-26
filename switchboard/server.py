"""An OpenAI-compatible HTTP server. The `model` field picks the adapter.

    python -m switchboard.server --model models/tiny --adapters models/tiny/adapters

The engine runs in one background thread. Web requests talk to it through a
queue, and tokens come back through an asyncio queue for each request.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import queue
import threading
import time
import traceback
import uuid
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI, HTTPException
from fastapi.responses import PlainTextResponse, StreamingResponse
from pydantic import BaseModel, Field

from .engine import Engine, EngineConfig, Request, Sampling
from .model import Decoder


class EngineThread:
    """Owns the engine. Nothing else may touch it, so it needs no locks."""

    def __init__(self, engine: Engine):
        self.engine = engine
        self.inbox: queue.Queue = queue.Queue()
        self.listeners: dict[int, tuple[asyncio.AbstractEventLoop, asyncio.Queue]] = {}
        self.finished: list[Request] = []  # the latest ones, for /metrics
        self.error: str | None = None
        self.thread = threading.Thread(target=self._loop, daemon=True)

    def _loop(self) -> None:
        try:
            while True:
                block = not self.engine.busy  # sleep when there is nothing to do
                try:
                    while True:
                        job = self.inbox.get(block=block)
                        if job is None:
                            return
                        job()
                        block = False
                except queue.Empty:
                    pass
                for r in self.engine.step():
                    self._tell(r, (r.output[-1], r.finish_reason))
                    if r.finish_reason:
                        self.listeners.pop(r.id, None)
                        self.finished = (self.finished + [r])[-1000:]
        except Exception:  # a crash must reach the clients, not hang them
            self.error = traceback.format_exc()
            print(self.error)
            for loop, q in self.listeners.values():
                loop.call_soon_threadsafe(q.put_nowait, RuntimeError("the engine stopped"))

    def _tell(self, r: Request, item) -> None:
        if r.id in self.listeners:
            loop, q = self.listeners[r.id]
            loop.call_soon_threadsafe(q.put_nowait, item)

    async def generate(self, prompt: list[int], adapter: str | None, sampling: Sampling):
        """Yield (token, finish_reason). Leaving the loop early aborts the request."""
        if self.error:
            raise RuntimeError("the engine stopped")
        loop, out = asyncio.get_running_loop(), asyncio.Queue()
        accepted: asyncio.Future = loop.create_future()
        arrival = self.engine.clock()

        def submit():
            try:
                r = self.engine.submit(prompt, adapter, sampling, arrival)
                self.listeners[r.id] = (loop, out)
                loop.call_soon_threadsafe(accepted.set_result, r)
            except (ValueError, KeyError) as e:
                loop.call_soon_threadsafe(accepted.set_exception, ValueError(str(e.args[0])))

        self.inbox.put(submit)
        r = await accepted
        reason = None
        try:
            while reason is None:
                item = await out.get()
                if isinstance(item, Exception):
                    raise item
                token, reason = item
                yield token, reason
        finally:
            if reason is None:

                def stop():
                    self.engine.abort(r)
                    self.listeners.pop(r.id, None)

                self.inbox.put(stop)


class TextStream:
    """Turns tokens into text pieces, and stops at a stop string.

    Text is held back while it could still change: a character split over two
    tokens, or the first letters of a stop string.
    """

    def __init__(self, tokenizer, stop: list[str], eos: tuple[int, ...]):
        self.tok, self.stop, self.eos = tokenizer, [s for s in stop if s], eos
        self.ids: list[int] = []
        self.sent = 0
        self.stopped = False

    def push(self, token: int, last: bool) -> str:
        if token not in self.eos:
            self.ids.append(token)
        text = self.tok.decode(self.ids, skip_special_tokens=True)
        cuts = [i for i in (text.find(s) for s in self.stop) if i >= 0]
        if cuts:
            self.stopped, end = True, min(cuts)
        elif last:
            end = len(text)
        else:
            end = len(text)
            while end > self.sent and text[end - 1] == "\ufffd":
                end -= 1
            for s in self.stop:
                for n in range(min(len(s) - 1, end), 0, -1):
                    if text[:end].endswith(s[:n]):
                        end -= n
                        break
        piece, self.sent = text[self.sent : max(end, self.sent)], max(end, self.sent)
        return piece


class Message(BaseModel):
    role: str
    content: str


class Params(BaseModel):
    model: str
    max_tokens: int = Field(128, ge=1)
    temperature: float = Field(0.0, ge=0)
    top_p: float = Field(1.0, gt=0, le=1)
    seed: int | None = None
    stop: str | list[str] | None = None
    stream: bool = False


class ChatParams(Params):
    messages: list[Message] = Field(min_length=1)


class CompletionParams(Params):
    prompt: str


def percentile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, round(q * (len(values) - 1)))] if values else 0.0


def create_app(engine: Engine, tokenizer, base_name: str = "base") -> FastAPI:
    worker = EngineThread(engine)

    @asynccontextmanager
    async def lifespan(_):
        worker.thread.start()
        yield
        worker.inbox.put(None)
        await asyncio.to_thread(worker.thread.join)

    app = FastAPI(title="Switchboard", lifespan=lifespan)

    async def respond(p: Params, prompt: str, chat: bool):
        if p.model != base_name and p.model not in engine.bank.registry:
            raise HTTPException(404, f"model {p.model!r} does not exist")
        ids = tokenizer.encode(prompt, add_special_tokens=False)
        stop = [p.stop] if isinstance(p.stop, str) else p.stop or []
        text = TextStream(tokenizer, stop, engine.model.cfg.eos_token_ids)
        sampling = Sampling(p.max_tokens, p.temperature, p.top_p, p.seed)
        tokens = worker.generate(ids, None if p.model == base_name else p.model, sampling)
        head = {"id": f"cmpl-{uuid.uuid4().hex[:20]}", "created": int(time.time()), "model": p.model}

        async def pieces():
            try:
                async for token, reason in tokens:
                    piece = text.push(token, last=reason is not None)
                    if text.stopped:
                        reason = "stop"
                    yield piece, reason
                    if reason:
                        return
            finally:
                await tokens.aclose()  # aborts the request if the client went away

        # Pull the first piece here, so a refused request is a 400 and not a broken stream.
        stream = pieces()
        try:
            first = await anext(stream)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        except RuntimeError as e:
            raise HTTPException(500, str(e)) from None

        if p.stream:
            kind = "chat.completion.chunk" if chat else "text_completion"

            async def events():
                def event(piece, reason):
                    body = {"delta": {"content": piece}} if chat else {"text": piece}
                    choice = {"index": 0, **body, "finish_reason": reason}
                    return f"data: {json.dumps({**head, 'object': kind, 'choices': [choice]})}\n\n"

                try:
                    yield event(*first)
                    if first[1] is None:
                        async for item in stream:
                            if item[0] or item[1]:
                                yield event(*item)
                    yield "data: [DONE]\n\n"
                finally:
                    await stream.aclose()

            return StreamingResponse(events(), media_type="text/event-stream")

        content, reason, count = first[0], first[1], 1
        if reason is None:
            async for piece, reason in stream:  # noqa: B007 (used below)
                content += piece
                count += 1
        body = {"message": {"role": "assistant", "content": content}} if chat else {"text": content}
        return {
            **head,
            "object": "chat.completion" if chat else "text_completion",
            "choices": [{"index": 0, **body, "finish_reason": reason}],
            "usage": {"prompt_tokens": len(ids), "completion_tokens": count, "total_tokens": len(ids) + count},
        }

    @app.post("/v1/chat/completions")
    async def chat(p: ChatParams):
        try:
            prompt = tokenizer.apply_chat_template(
                [m.model_dump() for m in p.messages], tokenize=False, add_generation_prompt=True
            )
        except Exception as e:  # templates raise their own errors for bad role orders
            raise HTTPException(400, f"chat template: {e}") from None
        return await respond(p, prompt, chat=True)

    @app.post("/v1/completions")
    async def completions(p: CompletionParams):
        return await respond(p, p.prompt, chat=False)

    @app.get("/v1/models")
    async def models():
        names = [base_name, *engine.bank.registry]
        return {"object": "list", "data": [{"id": n, "object": "model", "owned_by": "switchboard"} for n in names]}

    @app.get("/health")
    async def health():
        if worker.error:
            raise HTTPException(500, "the engine stopped")
        return {"status": "ok"}

    @app.get("/metrics")
    async def metrics():
        """Prometheus text format."""
        done, blocks = list(worker.finished), engine.blocks
        values = {f"switchboard_{k}_total": v for k, v in engine.stats.items()}
        values |= {
            "switchboard_adapter_loads_total": engine.bank.loads,
            "switchboard_requests_running": len(engine.running),
            "switchboard_requests_waiting": len(engine.waiting),
            "switchboard_kv_blocks_in_use": len(blocks.blocks) - blocks.num_free,
        }
        lines = [f"{k} {v}" for k, v in values.items()]
        for tenant in sorted({r.adapter or base_name for r in done}):
            ttft = [r.ttft for r in done if (r.adapter or base_name) == tenant]
            for q in (0.5, 0.99):
                lines.append(f'switchboard_ttft_seconds{{model="{tenant}",quantile="{q}"}} {percentile(ttft, q):.4f}')
        return PlainTextResponse("\n".join(lines) + "\n")

    return app


def main() -> None:
    import uvicorn
    from transformers import AutoTokenizer

    p = argparse.ArgumentParser(description="Serve one base model and a folder of LoRA adapters.")
    p.add_argument("--model", required=True)
    p.add_argument("--adapters", help="folder with one sub-folder per adapter")
    p.add_argument("--host", default="127.0.0.1")
    p.add_argument("--port", type=int, default=8000)
    p.add_argument("--max-batch", type=int, default=16)
    p.add_argument("--num-blocks", type=int, default=1024)
    p.add_argument("--adapter-slots", type=int, default=8)
    p.add_argument("--max-rank", type=int, default=16)
    p.add_argument("--policy", choices=("fair", "fcfs"), default="fair")
    a = p.parse_args()
    cuda = torch.cuda.is_available()
    model = Decoder.from_pretrained(a.model, torch.float16 if cuda else torch.float32, "cuda" if cuda else "cpu")
    engine = Engine(
        model,
        EngineConfig(
            max_batch=a.max_batch, num_blocks=a.num_blocks, adapter_slots=a.adapter_slots, max_rank=a.max_rank, policy=a.policy
        ),
    )
    if a.adapters:
        for path in sorted(Path(a.adapters).iterdir()):
            if (path / "adapter_config.json").exists():
                engine.add_adapter(path.name, path)
    print(f"serving {['base', *engine.bank.registry]}")
    uvicorn.run(create_app(engine, AutoTokenizer.from_pretrained(a.model)), host=a.host, port=a.port, log_level="warning")


if __name__ == "__main__":
    main()
