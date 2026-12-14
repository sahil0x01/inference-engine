from collections import deque

import torch

from .ragged import RaggedStep


class PagedKVCache:
    def __init__(self, model, capacity, page_size, num_pages):
        config = model.config
        if min(page_size, num_pages) < 1 or not 1 <= capacity <= config.max_position_embeddings:
            raise ValueError("Invalid KV page pool or context capacity")
        weights = model.embed_tokens.weight
        shape = (
            config.num_hidden_layers, num_pages, page_size,
            config.num_key_value_heads, config.head_dim,
        )
        self.keys = weights.new_zeros(shape)
        self.values = torch.zeros_like(self.keys)
        self.capacity = capacity
        self.query_heads = config.num_attention_heads
        self.page_size = page_size
        self.free = deque(range(num_pages))
        self.tables = {}
        self.wrapper = None
        if weights.is_cuda:
            from flashinfer import BatchPrefillWithPagedKVCacheWrapper

            workspace = torch.empty(64 * 1024**2, dtype=torch.uint8, device=weights.device)
            self.wrapper = BatchPrefillWithPagedKVCacheWrapper(workspace, "NHD", backend="fa2")

    def pages_for(self, length):
        return (length + self.page_size - 1) // self.page_size

    def missing_pages(self, slot, length):
        if not 1 <= length <= self.capacity:
            raise ValueError("Context exceeds configured capacity")
        return max(0, self.pages_for(length) - len(self.tables.get(slot, ())))

    def reserve(self, slot, length):
        needed = self.missing_pages(slot, length)
        if needed > len(self.free):
            raise RuntimeError("KV page pool exhausted")
        table = self.tables.setdefault(slot, [])
        table.extend(self.free.popleft() for _ in range(needed))

    def release(self, slot):
        self.free.extend(self.tables.pop(slot))

    def step(self, slots, starts, lengths):
        return PagedStep(self, slots, starts, lengths)


class PagedStep(RaggedStep):
    def __init__(self, cache, slots, starts, lengths):
        self._prepare_queries(cache, starts, lengths)
        page_size = cache.page_size
        device = cache.keys.device
        tables = [cache.tables[slot][:cache.pages_for(end)] for slot, end in zip(slots, self.kv_lengths)]
        if any(len(row) != cache.pages_for(end) for row, end in zip(tables, self.kv_lengths)):
            raise ValueError("Missing pages for packed input")
        self.write_indices = torch.tensor([
            row[position // page_size] * page_size + position % page_size
            for row, start, end in zip(tables, starts, self.kv_lengths)
            for position in range(start, end)
        ], device=device)
        if cache.wrapper is not None:
            from itertools import accumulate

            page_pointers = torch.tensor(
                list(accumulate(map(len, tables), initial=0)), dtype=torch.int32
            )
            page_ids = torch.tensor([page for row in tables for page in row], dtype=torch.int32)
            last_page_lengths = torch.tensor(
                [(end - 1) % page_size + 1 for end in self.kv_lengths], dtype=torch.int32
            )
            cache.wrapper.plan(
                self.q_offsets_cpu, page_pointers, page_ids, last_page_lengths,
                cache.query_heads, cache.keys.size(-2), cache.keys.size(-1), page_size,
                causal=True, q_data_type=cache.keys.dtype,
            )
        else:
            self.read_indices = torch.tensor([
                row[position // page_size] * page_size + position % page_size
                for row, end in zip(tables, self.kv_lengths)
                for position in range(end)
            ], device=device)

    def attend(self, layer, q, k, v):
        keys, values = self.cache.keys[layer], self.cache.values[layer]
        flat_keys, flat_values = keys.flatten(0, 1), values.flatten(0, 1)
        flat_keys.index_copy_(0, self.write_indices, k)
        flat_values.index_copy_(0, self.write_indices, v)

        if self.cache.wrapper is not None:
            return self.cache.wrapper.run(q, (keys, values))
        return self._cpu_attention(
            q, flat_keys.index_select(0, self.read_indices),
            flat_values.index_select(0, self.read_indices),
        )
