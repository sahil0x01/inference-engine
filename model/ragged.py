from itertools import accumulate

import torch
from torch.nn import functional as F


def host_tensor(values, *, dtype=torch.long, pinned=False):
    tensor = torch.tensor(values, dtype=dtype, device="cpu")
    return tensor.pin_memory() if pinned else tensor


class RaggedStep:
    def _prepare_queries(self, cache, starts, lengths, *, asynchronous=False):
        self.cache = cache
        self.q_lengths = lengths
        self.kv_lengths = [start + length for start, length in zip(starts, lengths)]
        device = cache.keys.device
        q_offsets = list(accumulate(lengths, initial=0))
        self.q_offsets_cpu = host_tensor(q_offsets, dtype=torch.int32, pinned=asynchronous)
        self.q_offsets = self.q_offsets_cpu.to(device, non_blocking=asynchronous)
        self.kv_offsets = host_tensor(
            list(accumulate(self.kv_lengths, initial=0)), dtype=torch.int32, pinned=asynchronous
        ).to(device, non_blocking=asynchronous)
        self.last_indices = host_tensor([end - 1 for end in q_offsets[1:]], pinned=asynchronous).to(
            device, non_blocking=asynchronous
        )
        self.positions = host_tensor([
            position for start, end in zip(starts, self.kv_lengths) for position in range(start, end)
        ], pinned=asynchronous).to(device, non_blocking=asynchronous)[None, :]

    def __init__(self, cache, slots, starts, lengths):
        self._prepare_queries(cache, starts, lengths)
        device = cache.keys.device
        capacity = cache.capacity
        self.write_indices = torch.tensor([
            slot * capacity + position
            for slot, start, end in zip(slots, starts, self.kv_lengths)
            for position in range(start, end)
        ], device=device)
        self.read_indices = None
        if any(starts):
            self.read_indices = torch.tensor([
                slot * capacity + position
                for slot, end in zip(slots, self.kv_lengths)
                for position in range(end)
            ], device=device)

    def attend(self, layer, q, k, v):
        keys = self.cache.keys[layer].flatten(0, 1)
        values = self.cache.values[layer].flatten(0, 1)
        keys.index_copy_(0, self.write_indices, k)
        values.index_copy_(0, self.write_indices, v)
        if self.read_indices is not None:
            k = keys.index_select(0, self.read_indices)
            v = values.index_select(0, self.read_indices)

        if q.is_cuda:
            from torch.nn.attention import SDPBackend, sdpa_kernel
            from torch.nn.attention.varlen import varlen_attn

            with sdpa_kernel(SDPBackend.FLASH_ATTENTION):
                return varlen_attn(
                    q, k, v, self.q_offsets, self.kv_offsets,
                    max(self.q_lengths), max(self.kv_lengths),
                    window_size=(-1, 0), enable_gqa=True,
                )

        return self._cpu_attention(q, k, v)

    def _cpu_attention(self, q, k, v):
        outputs = []
        for query, key, value in zip(
            q.split(self.q_lengths), k.split(self.kv_lengths), v.split(self.kv_lengths)
        ):
            q_count, kv_count = query.size(0), key.size(0)
            positions = torch.arange(kv_count - q_count, kv_count, device=q.device)
            columns = torch.arange(kv_count, device=q.device)
            mask = columns <= positions[:, None]
            output = F.scaled_dot_product_attention(
                query.transpose(0, 1), key.transpose(0, 1), value.transpose(0, 1),
                attn_mask=mask, enable_gqa=True,
            )
            outputs.append(output.transpose(0, 1))
        return torch.cat(outputs)
