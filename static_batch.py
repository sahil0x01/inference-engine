from collections import deque
from dataclasses import dataclass, field

import torch

from model.kv_cache import KVCache


@dataclass
class Request:
    request_id: int
    prompt: tuple[int, ...]
    max_new_tokens: int
    output: list[int] = field(default_factory=list)
    finish_reason: str | None = None


@dataclass(frozen=True)
class TokenEvent:
    request_id: int
    token_id: int
    finish_reason: str | None


class StaticBatcher:
    def __init__(self, model, batch_size, pad_token_id, eos_token_id=None, *, use_cache=False):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        self.model = model
        self.batch_size = batch_size
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.use_cache = use_cache
        self.cache = None
        self.waiting = deque()
        self.active = []
        self.next_id = 0

    def submit(self, prompt, max_new_tokens):
        tokens = tuple(prompt)
        if not tokens or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and a nonnegative token budget")
        request = Request(self.next_id, tokens, max_new_tokens)
        self.next_id += 1
        if max_new_tokens == 0:
            request.finish_reason = "length"
        else:
            self.waiting.append(request)
        return request

    def _admit(self):
        count = min(len(self.waiting), self.batch_size)
        self.active = [self.waiting.popleft() for _ in range(count)]
        lengths = [len(r.prompt) for r in self.active]
        self.width = max(lengths)
        capacity = self.width + max(r.max_new_tokens for r in self.active)
        if self.use_cache:
            self.cache = KVCache(self.model, count, capacity - 1)
        width = self.width if self.use_cache else capacity
        buffer = torch.full((count, width), self.pad_token_id, dtype=torch.long)
        for row, request in enumerate(self.active):
            buffer[row, :lengths[row]] = torch.tensor(request.prompt)
        device = self.model.embed_tokens.weight.device
        self.ids = buffer.to(device)
        self.rows = torch.arange(count, device=device)
        self.ends = torch.tensor(lengths, device=device) - 1
        self.uniform = min(lengths) == self.width

    @torch.inference_mode()
    def step(self):
        if not self.active:
            if not self.waiting:
                return []
            self._admit()

        last = None if self.uniform else self.ends
        if self.cache is None:
            logits = self.model(self.ids[:, :self.width], last_only=True, last_indices=last)
        else:
            logits = self.model(
                self.ids,
                last_only=True,
                last_indices=None if self.cache.size else last,
                cache=self.cache,
            )
        predictions = logits[:, 0].argmax(dim=-1)
        events = []
        for request, token in zip(self.active, predictions.tolist()):
            if request.finish_reason is not None:
                continue
            request.output.append(token)
            if token == self.eos_token_id:
                request.finish_reason = "eos"
            elif len(request.output) == request.max_new_tokens:
                request.finish_reason = "length"
            events.append(TokenEvent(request.request_id, token, request.finish_reason))

        if all(r.finish_reason is not None for r in self.active):
            self.active.clear()
            self.cache = None
        elif self.cache is not None:
            self.ids = predictions[:, None]
        else:
            self.width += 1
            self.ends += 1
            self.ids[self.rows, self.ends] = predictions
        return events

    def stream(self):
        while self.active or self.waiting:
            yield from self.step()
