# How Switchboard works

Follow one request from the HTTP call to the last token. Each section names the code to read next to it.

## 1. A model predicts one token at a time

`model.py`. The network takes token ids and returns a score for every possible next token. To write 50 tokens it has to run 50 times. Every layer does two things: attention lets a token look at earlier tokens, and the MLP then works on each token alone.

Attention compares a **query** from the current token with the **keys** of earlier tokens, and mixes their **values** by how well they match. The keys and values of old tokens never change, so computing them again at every step would be a waste.

## 2. The KV cache, in pages

`kv.py`. So we keep them. That is the KV cache, and in serving it fills the memory left over by the weights.

One long buffer per request wastes memory, because nobody knows how long an answer will be. Switchboard cuts the cache into blocks of 16 tokens, the way an operating system cuts memory into pages. A request holds a list of block ids and asks for another block when it needs one.

- `BlockManager` does the bookkeeping: who uses which block, and which ones are free.
- `KVPool` holds the tensors.
- `PagedView` joins them for one forward pass: it writes the new keys and values, then gathers each request's blocks so attention can read them. Short requests are padded, and the mask hides the padding.

If the blocks run out, the request that joined last is **preempted**. Its blocks are freed and it goes back to the front of the queue with the tokens it has already written, to be computed again later. Its answer does not change.

## 3. Prefix reuse

Many requests start with the same system prompt. When a block is full, it gets a key: a hash of its tokens and of the key of the block before it. A new request looks up its own keys from the start and takes over every block that matches.

A block with no users stays in the pool with its contents until the space is needed. The oldest goes first, and within a request the end goes before the start, because the start is what others share.

The last token of a prompt is never taken from the cache. Its output scores are needed to choose the next token, so it has to run.

**With LoRA the key must contain the adapter.** The adapter changes the layers that make keys and values, so the same words under two adapters give different contents. `bench/isolation.py` measures what happens when that is forgotten.

## 4. LoRA

`lora.py`. Fine-tuning normally changes a weight matrix W. LoRA leaves W alone and learns `B @ A`, where A squeezes the input down to a few numbers (the rank, 8 here) and B expands it again. The layer computes `W x + scale * B (A x)`. B starts at zero, so training starts from exactly the base model.

There are two ways to serve that:

- **Merge** `scale * B @ A` into W. No extra work per token, but the model now belongs to one customer until you take it out again.
- **Keep it separate.** W x is the same matrix for every request, so a batch can be shared, and each row adds its own small term.

`AdapterBank` holds the A and B of all loaded adapters in one tensor per layer, shaped `(slots, rank, in)`. A batch is a list of slot numbers. `a[slots]` picks one A for each row and `torch.bmm` multiplies all rows at once. Adapters with a smaller rank are padded with zeros. Slot 0 is all zeros and means the base model.

Slots are limited. If all are taken, the least recently used adapter that no running request needs is replaced. If every slot is in use, the request waits, and after `slot_patience` steps nobody else is let in until one comes free. Without that rule, busy customers could keep a rare one out forever.

## 5. The scheduler

`engine.py`. With **static batching** a batch starts together and ends when its longest answer is done. With **continuous batching** requests join and leave between any two steps, so a finished row is refilled at once.

One call of `Engine.step()`:

1. `_admit` moves requests from the queue into the batch while there is room, memory and an adapter slot.
2. Requests that have read their prompt get one new token each (decode).
3. Requests that have not read their prompt get up to `prefill_budget` tokens of it (prefill). Long prompts are split over several steps, so they do not freeze everybody else's stream.

There is no "prefill" or "decode" state in the code. A request with one uncomputed token decodes, and a request with more prefills. That is also why a preempted request needs no special case.

**Fair turns.** First come, first served lets one customer with a thousand requests block everyone. `FairShare` keeps a counter of work done per customer, where an output token counts double, and the waiting customer with the lowest counter goes next. A customer that comes back after a break starts at the lowest counter among those active, so nobody can save up credit while idle.

## 6. The server

`server.py`. The engine is a plain loop and web requests are asynchronous, so the engine gets its own thread and is the only one that touches its state. Requests go in through a queue, and tokens come back through one queue per request. That avoids locks.

When a streaming client disconnects, its request is aborted and the blocks are freed. Streaming holds text back in two cases: half of a multi-byte character, and the first letters of a possible stop string.

## 7. Training

`train.py`. Each example is a chat that ends with the right answer. The loss counts only the answer tokens. The adapter is saved in the PEFT format, so PEFT and vLLM load it unchanged.

`demo/make_tiny.py` trains the tiny base model too, and two things went wrong on the way:

- The first version learned the shape of the record but guessed the order numbers, with the loss stuck near 0.79. Mixing in a second task, repeating random tokens, taught it to copy.
- That base had only ever seen one record layout, and adapters could not move it to another (loss stuck near 0.50). Pretraining on random layouts gave it a skill that the adapters could reuse. A fine-tune can only build on what the base already knows.

## Things to try

- Set `isolate_adapters=False` and run the tests.
- Change `block_size` to 1 and to 128. What gets better and what gets worse?
- Remove the floor in `FairShare.on_arrival` and write a test that shows the problem.
- Add n-gram speculative decoding: guess the next tokens from the prompt and check them all in one pass.
- Save the gathered A and B between steps while the batch stays the same. Is it faster?
