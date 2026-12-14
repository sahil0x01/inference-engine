import torch


class KVCache:
    def __init__(self, model, batch_size, capacity):
        cfg = model.config
        if batch_size < 1 or not 1 <= capacity <= cfg.max_position_embeddings:
            raise ValueError("Invalid KV cache batch size or capacity")
        shape = (
            cfg.num_hidden_layers,
            batch_size,
            cfg.num_key_value_heads,
            capacity,
            cfg.head_dim,
        )
        self.keys = model.embed_tokens.weight.new_empty(shape)
        self.values = torch.empty_like(self.keys)
        self.capacity = capacity
        self.size = 0
        self.next_positions = None
        self.mask = None

    @property
    def decoding(self):
        return self.size > 0

    def prepare(self, ids, last_indices):
        batch, length = ids.shape
        if batch != self.keys.size(1) or length < 1 or self.size + length > self.capacity:
            raise ValueError("Input does not fit this KV cache")
        if self.size:
            if length != 1 or last_indices is not None:
                raise ValueError("Decode expects one new token per row")
            return self.next_positions

        positions = torch.arange(length, device=ids.device).unsqueeze(0)
        if last_indices is None:
            self.next_positions = positions[:, -1:] + 1
        else:
            self.next_positions = last_indices[:, None] + 1
            valid = torch.ones(batch, self.capacity, device=ids.device, dtype=torch.bool)
            valid[:, :length] = positions < self.next_positions
            self.mask = valid[:, None, None, :]
        return positions

    def write(self, layer, k, v):
        end = self.size + k.size(2)
        self.keys[layer, :, :, self.size:end].copy_(k)
        self.values[layer, :, :, self.size:end].copy_(v)
        if not self.size:
            return k, v, None
        mask = None if self.mask is None else self.mask[..., :end]
        return self.keys[layer, :, :, :end], self.values[layer, :, :, :end], mask

    def advance(self, length):
        if self.size:
            self.next_positions += length
        self.size += length
