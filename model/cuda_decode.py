from bisect import bisect_left
from itertools import accumulate

import torch

from .paged_cache import PagedStep
from .ragged import host_tensor


def pad_decode(cache, scratch_pages, bucket, slots, starts):
    pages = [
        cache.tables[slot][:cache.pages_for(start + 1)]
        for slot, start in zip(slots, starts)
    ]
    positions = list(starts)
    for row in range(len(slots), bucket):
        scratch_index, offset = divmod(row, cache.page_size)
        pages.append([scratch_pages[scratch_index]])
        positions.append(offset)
    addresses = [
        table[position // cache.page_size] * cache.page_size + position % cache.page_size
        for table, position in zip(pages, positions)
    ]
    pointers = list(accumulate(map(len, pages), initial=0))
    page_ids = [page for table in pages for page in table]
    last_lengths = [position % cache.page_size + 1 for position in positions]
    return positions, addresses, pointers, page_ids, last_lengths


class DecodeStep(PagedStep):
    def __init__(self, cache, size):
        from flashinfer import BatchDecodeWithPagedKVCacheWrapper

        self.cache = cache
        device = cache.keys.device
        self.positions = torch.zeros((1, size), device=device, dtype=torch.long)
        self.last_indices = torch.arange(size, device=device)
        self.write_indices = torch.zeros(size, device=device, dtype=torch.long)
        self.ids = torch.zeros(size, device=device, dtype=torch.long)
        pointers = torch.empty(size + 1, device=device, dtype=torch.int32)
        page_ids = torch.empty(size * cache.pages_for(cache.capacity), device=device, dtype=torch.int32)
        last_lengths = torch.empty(size, device=device, dtype=torch.int32)
        self.wrapper = BatchDecodeWithPagedKVCacheWrapper(
            cache.workspace, "NHD", use_cuda_graph=True, use_tensor_cores=True, backend="fa2",
            paged_kv_indptr_buffer=pointers,
            paged_kv_indices_buffer=page_ids,
            paged_kv_last_page_len_buffer=last_lengths,
        )

    def attend(self, layer, q, k, v):
        keys, values = self.write(layer, k, v)
        return self.wrapper.run(q, (keys, values))

    def update(self, padded, ids):
        positions, addresses, pointers, page_ids, last_lengths = padded
        asynchronous = isinstance(ids, torch.Tensor)
        if asynchronous:
            self.ids[:ids.numel()].copy_(ids, non_blocking=True)
            self.ids[ids.numel():].zero_()
        else:
            self.ids.copy_(torch.tensor(ids + [0] * (self.ids.numel() - len(ids))))
        self.positions[0].copy_(host_tensor(positions, pinned=asynchronous), non_blocking=asynchronous)
        self.write_indices.copy_(host_tensor(addresses, pinned=asynchronous), non_blocking=asynchronous)
        self.wrapper.plan(
            host_tensor(pointers, dtype=torch.int32, pinned=asynchronous),
            host_tensor(page_ids, dtype=torch.int32, pinned=asynchronous),
            host_tensor(last_lengths, dtype=torch.int32, pinned=asynchronous),
            self.cache.query_heads, self.cache.keys.size(-2), self.cache.keys.size(-1),
            self.cache.page_size, q_data_type=self.cache.keys.dtype, disable_split_kv=True,
        )


class CudaDecode:
    @torch.inference_mode()
    def __init__(self, model, cache, buckets, *, replay, scratch_pages=None):
        self.model = model
        self.cache = cache
        self.buckets = tuple(sorted(set(buckets)))
        self.steps = {}
        self.graphs = {}
        self.scratch_pages = scratch_pages if scratch_pages is not None else [
            cache.tables[slot][0] for slot in self.reserve_scratch(cache, self.buckets[-1])
        ]
        device = cache.keys.device
        with torch.cuda.device(device):
            for size in self.buckets:
                step = DecodeStep(cache, size)
                self.steps[size] = step
                step.update(pad_decode(cache, self.scratch_pages, size, [], []), [])
                stream = torch.cuda.Stream(device=device)
                stream.wait_stream(torch.cuda.current_stream(device))
                with torch.cuda.stream(stream):
                    for _ in range(3):
                        model.forward_packed(step.ids, step)
                torch.cuda.current_stream(device).wait_stream(stream)
                if replay:
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, stream=stream):
                        output = model.forward_packed(step.ids, step)
                    self.graphs[size] = (graph, output)

    @staticmethod
    def reserve_scratch(cache, maximum):
        slots = range(-1, -1 - cache.pages_for(maximum), -1)
        for slot in slots:
            cache.reserve(slot, 1)
        return slots

    def supports(self, size):
        return 0 < size <= self.buckets[-1]

    def run(self, slots, starts, ids):
        size = self.buckets[bisect_left(self.buckets, len(ids))]
        step = self.steps[size]
        step.update(pad_decode(self.cache, self.scratch_pages, size, slots, starts), ids)
        if size not in self.graphs:
            return self.model.forward_packed(step.ids, step)[:len(ids)]
        graph, output = self.graphs[size]
        graph.replay()
        return output[:len(ids)]
