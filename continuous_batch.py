from collections import deque
from itertools import chain

import torch

from model.paged_cache import PagedKVCache
from model.prefix_cache import PrefixKVCache
from model.ragged import RaggedStep
from model.slot_cache import SlotCache
from static_batch import Request, TokenEvent


class ContinuousBatcher:
    def __init__(
        self, model, batch_size, pad_token_id, eos_token_id=None, *,
        capacity, token_budget=None, ragged=False, num_pages=None, page_size=16, prefix_cache=False,
    ):
        if batch_size < 1:
            raise ValueError("Batch size must be positive")
        if token_budget is not None and token_budget < batch_size:
            raise ValueError("Token budget must cover one decode token per slot")
        self.token_budget = token_budget
        self.paged = num_pages is not None
        if prefix_cache and not self.paged:
            raise ValueError("Prefix caching requires a paged KV cache")
        self.prefix_cache = prefix_cache
        self.ragged = ragged or self.paged
        self.cuda_decode = None
        self.decode_wrapper_steps = 0
        self.mixed_steps = 0
        self.preemptions = 0
        self.prefill_offsets = {}
        self.model = model
        self.pad_token_id = pad_token_id
        self.eos_token_ids = (
            frozenset() if eos_token_id is None
            else frozenset((eos_token_id,)) if isinstance(eos_token_id, int)
            else frozenset(eos_token_id)
        )
        if self.paged:
            cache_type = PrefixKVCache if prefix_cache else PagedKVCache
            self.cache = cache_type(model, capacity, page_size, num_pages)
            self.num_pages = num_pages
        else:
            self.cache = SlotCache(model, batch_size, capacity)
        self.free_slots = deque(range(batch_size))
        self.waiting = deque()
        self.active = {}
        self.next_id = 0

    def enable_cuda_decode(self, buckets, *, replay=True):
        from model.cuda_decode import CudaDecode

        buckets = tuple(buckets)
        if not buckets or min(buckets) < 1:
            raise ValueError("Expected positive decode batch sizes")
        if not self.paged or self.cache.workspace is None:
            raise ValueError("CUDA decode requires a CUDA paged KV cache")
        if self.cuda_decode is not None or self.active or self.waiting:
            raise ValueError("Configure CUDA decode before serving requests")
        scratch_pages = self.cache.pages_for(max(buckets))
        if len(self.cache.free) <= scratch_pages:
            raise ValueError("KV pool needs room for scratch and request pages")
        self.cuda_decode = CudaDecode(self.model, self.cache, buckets, replay=replay)
        self.num_pages -= scratch_pages

    def submit(self, prompt, max_new_tokens):
        tokens = tuple(prompt)
        if not tokens or max_new_tokens < 0:
            raise ValueError("Expected a nonempty prompt and a nonnegative token budget")
        max_length = len(tokens) + max_new_tokens - 1
        if max_new_tokens and max_length > self.cache.capacity:
            raise ValueError("Request exceeds slot capacity")
        if max_new_tokens and self.paged and self.cache.pages_for(max_length) > self.num_pages:
            raise ValueError("Request cannot fit in the page pool")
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

        if decoding:
            ends = [None] * len(slots)
        return self._emit(slots, ends, logits)

    def _run_ragged(self, decoding, prefilling, counts):
        slots = decoding + prefilling
        if not slots:
            return []
        decode_requests = [self.active[slot] for slot in decoding]
        starts = [len(r.prompt) + len(r.output) - 1 for r in decode_requests]
        starts.extend(self.prefill_offsets[slot] for slot in prefilling)
        lengths = [1] * len(decoding) + counts
        chunks = [
            (self.active[slot].prompt + tuple(self.active[slot].output))[start:start + count]
            for slot, start, count in zip(prefilling, starts[len(decoding):], counts)
        ]
        ids = list(chain((r.output[-1] for r in decode_requests), chain.from_iterable(chunks)))
        if decoding and prefilling:
            self.mixed_steps += 1
        if not prefilling and self.cuda_decode is not None and self.cuda_decode.supports(len(ids)):
            logits = self.cuda_decode.run(slots, starts, ids)
            self.decode_wrapper_steps += 1
            lengths_after = [start + 1 for start in starts]
        else:
            if self.paged:
                step = self.cache.step(slots, starts, lengths)
            else:
                step = RaggedStep(self.cache, slots, starts, lengths)
            logits = self.model.forward_packed(torch.tensor(ids, device=step.positions.device), step)
            lengths_after = step.kv_lengths
        if self.prefix_cache:
            for slot, start, end in zip(slots, starts, lengths_after):
                request = self.active[slot]
                tokens = request.prompt + tuple(request.output)
                self.cache.publish(slot, tokens, start, end)
        ends = [None] * len(decoding) + lengths_after[len(decoding):]
        return self._emit(slots, ends, logits)

    def _emit(self, slots, ends, logits):
        events = []
        tokens = logits[:, 0].argmax(-1).tolist()
        for slot, end, token in zip(slots, ends, tokens):
            request = self.active[slot]
            if end is not None:
                if end < len(request.prompt) + len(request.output):
                    self.prefill_offsets[slot] = end
                    continue
                del self.prefill_offsets[slot]
            request.output.append(token)
            if token in self.eos_token_ids:
                request.finish_reason = "eos"
            elif len(request.output) == request.max_new_tokens:
                request.finish_reason = "length"
            if request.finish_reason is not None:
                self._release(slot)
            events.append(TokenEvent(request.request_id, token, request.finish_reason))
        return events

    def _release(self, slot):
        request = self.active.pop(slot)
        if self.paged:
            self.cache.release(slot)
        self.free_slots.append(slot)
        return request

    def _reserve_decode_pages(self):
        preempted = []
        while True:
            lengths = {
                slot: len(r.prompt) + len(r.output)
                for slot, r in self.active.items() if slot not in self.prefill_offsets
            }
            needed = sum(self.cache.missing_pages(slot, length) for slot, length in lengths.items())
            if needed <= len(self.cache.free):
                for slot, length in lengths.items():
                    self.cache.reserve(slot, length)
                break
            slot = next(reversed(self.active))
            self.prefill_offsets.pop(slot, None)
            preempted.append(self._release(slot))
        self.waiting.extendleft(preempted)
        self.preemptions += len(preempted)
        return bool(preempted)

    def _admit(self):
        while self.waiting and self.free_slots:
            request = self.waiting[0]
            matches = []
            if self.paged:
                tokens = request.prompt + tuple(request.output)
                length = len(tokens)
                needed = self.cache.pages_for(length)
                if self.prefix_cache:
                    matches = self.cache.match(tokens)
                    needed -= sum(page not in self.cache.free for page in matches)
                if needed + len(self.active) > len(self.cache.free):
                    break
                if self.prefix_cache:
                    self.cache.attach(self.free_slots[0], matches)
                self.cache.reserve(self.free_slots[0], length)
            slot = self.free_slots.popleft()
            self.active[slot] = self.waiting.popleft()
            self.prefill_offsets[slot] = len(matches) * self.cache.page_size if matches else 0

    @torch.inference_mode()
    def step(self):
        preempted = self.paged and self._reserve_decode_pages()
        if not preempted:
            self._admit()
        decoding = [slot for slot in self.active if slot not in self.prefill_offsets]

        remaining = None if self.token_budget is None else self.token_budget - len(decoding)
        prefilling, counts = [], []
        for slot, offset in self.prefill_offsets.items():
            if remaining == 0:
                break
            request = self.active[slot]
            count = len(request.prompt) + len(request.output) - offset
            if remaining is not None:
                count = min(count, remaining)
                remaining -= count
            prefilling.append(slot)
            counts.append(count)

        if self.ragged:
            return self._run_ragged(decoding, prefilling, counts)
        return self._run(decoding, decoding=True) + self._run(
            prefilling, decoding=False, counts=counts
        )

    def stream(self):
        while self.active or self.waiting:
            yield from self.step()
