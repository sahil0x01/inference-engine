from collections import deque

import torch

from model.slot_cache import SlotCache
from static_batch import Request, TokenEvent


class ContinuousBatcher:
    def __init__(self, model, batch_size, pad_token_id, eos_token_id=None, *, capacity, token_budget=None):
        if token_budget is not None and token_budget < batch_size:
            raise ValueError("Token budget must cover one decode token per slot")
        self.token_budget = token_budget
        self.prefill_offsets = {}
        self.model = model
        self.pad_token_id = pad_token_id
        self.eos_token_id = eos_token_id
        self.cache = SlotCache(model, batch_size, capacity)
        self.free_slots = deque(range(batch_size))
        self.waiting = deque()
        self.active = {}
        self.next_id = 0

    def submit(self, prompt, max_new_tokens):
        tokens = tuple(prompt)
        if not tokens or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and a nonnegative token budget")
        if max_new_tokens and len(tokens) + max_new_tokens - 1 > self.cache.capacity:
            raise ValueError("Request exceeds slot capacity")
        request = Request(self.next_id, tokens, max_new_tokens)
        self.next_id += 1
        if max_new_tokens == 0:
            request.finish_reason = "length"
        else:
            self.waiting.append(request)
        return request

    def _run(self, slots, *, decoding, counts=None):
        if not slots:
            return []
        requests = [self.active[slot] for slot in slots]
        device = self.cache.keys.device
        if decoding:
            lengths = [len(r.prompt) + len(r.output) for r in requests]
            ids = torch.tensor([[r.output[-1]] for r in requests], device=device)
            last_indices = None
            step = self.cache.step(slots, lengths, decoding=True)
        else:
            starts = [self.prefill_offsets[slot] for slot in slots]
            ends = [start + count for start, count in zip(starts, counts)]
            width = max(counts)
            ids = torch.tensor([
                r.prompt[start:end] + (self.pad_token_id,) * (width - count)
                for r, start, end, count in zip(requests, starts, ends, counts)
            ], device=device)
            last_indices = torch.tensor(counts, device=device) - 1
            step = self.cache.step(slots, counts, decoding=False, starts=starts)
        logits = self.model(ids, last_only=True, last_indices=last_indices, cache=step)

        events = []
        tokens = logits[:, 0].argmax(-1).tolist()
        for row, (slot, request, token) in enumerate(zip(slots, requests, tokens)):
            if not decoding:
                if ends[row] < len(request.prompt):
                    self.prefill_offsets[slot] = ends[row]
                    continue
                del self.prefill_offsets[slot]
            request.output.append(token)
            if token == self.eos_token_id:
                request.finish_reason = "eos"
            elif len(request.output) == request.max_new_tokens:
                request.finish_reason = "length"
            if request.finish_reason is not None:
                del self.active[slot]
                self.free_slots.append(slot)
            events.append(TokenEvent(request.request_id, token, request.finish_reason))
        return events

    @torch.inference_mode()
    def step(self):
        decoding = [slot for slot in self.active if slot not in self.prefill_offsets]
        while self.waiting and self.free_slots:
            slot = self.free_slots.popleft()
            self.active[slot] = self.waiting.popleft()
            self.prefill_offsets[slot] = 0

        remaining = None if self.token_budget is None else self.token_budget - len(decoding)
        prefilling, counts = [], []
        for slot, offset in self.prefill_offsets.items():
            if remaining == 0:
                break
            count = len(self.active[slot].prompt) - offset
            if remaining is not None:
                count = min(count, remaining)
                remaining -= count
            prefilling.append(slot)
            counts.append(count)

        return self._run(decoding, decoding=True) + self._run(
            prefilling, decoding=False, counts=counts
        )

    def stream(self):
        while self.active or self.waiting:
            yield from self.step()
