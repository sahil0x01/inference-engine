from dataclasses import dataclass

import torch

from continuous_batch import ContinuousBatcher
from model.cuda_decode import CudaDecode
from model.paged_cache import PagedStep
from model.ragged import host_tensor
from static_batch import TokenEvent


@dataclass(frozen=True)
class ScheduledRow:
    slot: int
    start: int
    count: int
    produces_token: bool
    source_row: int | None = None

    @property
    def end(self):
        return self.start + self.count


@dataclass
class InFlight:
    rows: list[ScheduledRow]
    device_tokens: torch.Tensor
    host_tokens: torch.Tensor
    ready: torch.cuda.Event | None


class OverlapBatcher(ContinuousBatcher):
    def __init__(self, *args, overlap=True, **kwargs):
        if kwargs.get("num_pages") is None:
            raise ValueError("Overlap scheduling requires paged KV storage")
        super().__init__(*args, **kwargs)
        self.overlap = overlap
        self.pending = None
        self.launch_index = 0
        self.overlapped_steps = 0
        self.discarded_tokens = 0
        self.prefill_wrappers = [self.cache.wrapper]
        if overlap and self.cache.wrapper is not None:
            self.prefill_wrappers.append(self.cache.new_prefill_wrapper())
        self.decode_banks = []

    def enable_cuda_decode(self, buckets, *, replay=True):
        super().enable_cuda_decode(buckets, replay=replay)
        self.decode_banks.append(self.cuda_decode)
        if self.overlap:
            self.decode_banks.append(CudaDecode(
                self.model, self.cache, self.cuda_decode.buckets,
                replay=replay, scratch_pages=self.cuda_decode.scratch_pages,
            ))

    def _plan(self):
        previous = {} if self.pending is None else {
            row.slot: (i, row) for i, row in enumerate(self.pending.rows)
        }
        decodes, prefills = [], []
        for slot, request in self.active.items():
            if request.finish_reason is not None:
                continue
            length = len(request.prompt) + len(request.output)
            if slot in previous:
                index, row = previous[slot]
                if row.produces_token:
                    if len(request.output) + 1 < request.max_new_tokens:
                        decodes.append(ScheduledRow(slot, row.end, 1, True, index))
                else:
                    prefills.append((slot, row.end, length))
            elif slot in self.prefill_offsets:
                prefills.append((slot, self.prefill_offsets[slot], length))
            else:
                decodes.append(ScheduledRow(slot, length - 1, 1, True))

        budget = None if self.token_budget is None else self.token_budget - len(decodes)
        rows = decodes.copy()
        for slot, start, end in prefills:
            count = end - start if budget is None else min(end - start, budget)
            if not count:
                break
            rows.append(ScheduledRow(slot, start, count, start + count == end))
            if budget is not None:
                budget -= count
        return rows, len(decodes)

    def _launch(self, rows, decode_count):
        if not rows:
            return None
        if sum(self.cache.missing_pages(row.slot, row.end) for row in rows) > len(self.cache.free):
            return None
        ids, destinations, sources = [], [], []
        for row in rows:
            self.cache.reserve(row.slot, row.end)
            request = self.active[row.slot]
            if row.source_row is None:
                sequence = request.prompt + tuple(request.output)
                ids.extend(sequence[row.start:row.end])
            else:
                destinations.append(len(ids))
                sources.append(row.source_row)
                ids.append(0)

        device = self.cache.keys.device
        asynchronous = device.type == "cuda"

        def transfer(values):
            return host_tensor(values, pinned=asynchronous).to(device, non_blocking=asynchronous)

        input_ids = transfer(ids)
        if sources:
            input_ids.index_copy_(0, transfer(destinations), self.pending.device_tokens[transfer(sources)])

        slots = [row.slot for row in rows]
        starts = [row.start for row in rows]
        bank = self.launch_index % len(self.prefill_wrappers)
        if 0 < decode_count < len(rows):
            self.mixed_steps += 1
        if decode_count == len(rows) and self.decode_banks and self.decode_banks[bank].supports(len(rows)):
            logits = self.decode_banks[bank].run(slots, starts, input_ids)
            self.decode_wrapper_steps += 1
        else:
            step = PagedStep(
                self.cache, slots, starts, [row.count for row in rows],
                asynchronous=asynchronous, wrapper=self.prefill_wrappers[bank],
            )
            logits = self.model.forward_packed(input_ids, step)
        tokens = logits[:, 0].argmax(-1)
        host = tokens.to("cpu", non_blocking=asynchronous)
        ready = None
        if asynchronous:
            ready = torch.cuda.Event()
            ready.record(torch.cuda.current_stream(device))
        self.launch_index += 1
        return InFlight(rows, tokens, host, ready)

    def _retire(self, batch, next_batch=None):
        if batch is None:
            return []
        if batch.ready is not None:
            batch.ready.synchronize()
        pinned = set() if next_batch is None else {row.slot for row in next_batch.rows}
        events = []
        for row, token in zip(batch.rows, batch.host_tokens.tolist()):
            slot = row.slot
            request = self.active[slot]
            if request.finish_reason is not None:
                self.discarded_tokens += 1
                self._release(slot)
                continue
            if self.prefix_cache:
                self.cache.publish(slot, request.prompt + tuple(request.output), row.start, row.end)
            if not row.produces_token:
                self.prefill_offsets[slot] = row.end
                continue
            self.prefill_offsets.pop(slot, None)
            request.output.append(token)
            if token in self.eos_token_ids:
                request.finish_reason = "eos"
            elif len(request.output) == request.max_new_tokens:
                request.finish_reason = "length"
            if request.finish_reason is not None and slot not in pinned:
                self._release(slot)
            events.append(TokenEvent(request.request_id, token, request.finish_reason))
        return events

    @torch.inference_mode()
    def step(self):
        preempted = self.pending is None and self._reserve_decode_pages()
        if not preempted:
            self._admit()
        rows, decode_count = self._plan()
        new = self._launch(rows, decode_count)
        if not self.overlap:
            return self._retire(new)
        if new is not None and self.pending is not None:
            self.overlapped_steps += 1
        events = self._retire(self.pending, new)
        self.pending = new
        return events
