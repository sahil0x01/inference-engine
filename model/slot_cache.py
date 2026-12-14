import torch


class SlotCache:
    def __init__(self, model, slots, capacity):
        config = model.config
        if slots < 1 or not 1 <= capacity <= config.max_position_embeddings:
            raise ValueError("Invalid slot count or context capacity")
        shape = (
            config.num_hidden_layers, slots, capacity,
            config.num_key_value_heads, config.head_dim,
        )
        self.keys = model.embed_tokens.weight.new_zeros(shape)
        self.values = torch.zeros_like(self.keys)
        self.capacity = capacity

    def step(self, slots, lengths, *, decoding, starts=None):
        return SlotCacheStep(self, slots, lengths, decoding, starts)


class SlotCacheStep:
    def __init__(self, storage, slots, lengths, decoding, starts):
        self.storage = storage
        self.decoding = decoding
        self.continuing = starts is not None and any(starts)
        device = storage.keys.device
        self.slots = torch.tensor(slots, device=device)
        lengths_gpu = torch.tensor(lengths, device=device)
        if decoding:
            self.positions = lengths_gpu[:, None] - 1
            columns = torch.arange(max(lengths), device=device)
            self.mask = (columns[None, :] < lengths_gpu[:, None])[:, None, None, :]
            self.width = max(lengths)
        elif self.continuing:
            width = max(lengths)
            self.width = max(start + length for start, length in zip(starts, lengths))
            offsets = torch.tensor(starts, device=device)[:, None]
            columns = torch.arange(self.width, device=device)
            self.positions = offsets + torch.arange(width, device=device)
            limits = torch.minimum(self.positions, offsets + lengths_gpu[:, None] - 1)
            self.mask = (columns <= limits[:, :, None])[:, None, :, :]
            indices = [
                row * width + column
                for row, length in enumerate(lengths)
                for column in range(length)
            ]
            self.writes = torch.tensor(indices, device=device)
            rows = self.writes // width
            self.write_slots = self.slots[rows]
            self.write_positions = self.positions[rows, self.writes % width]
        else:
            self.width = max(lengths)
            self.positions = torch.arange(self.width, device=device)[None, :]
            self.mask = None

    def prepare(self, ids, last_indices):
        return self.positions

    def write(self, layer, k, v):
        rows = self.slots[:, None]
        keys, values = self.storage.keys[layer], self.storage.values[layer]
        if self.continuing:
            selected = (self.write_slots, self.write_positions)
            keys[selected] = k.transpose(1, 2).flatten(0, 1)[self.writes]
            values[selected] = v.transpose(1, 2).flatten(0, 1)[self.writes]
        else:
            keys[rows, self.positions] = k.transpose(1, 2)
            values[rows, self.positions] = v.transpose(1, 2)
        if not self.decoding and not self.continuing:
            return k, v, None
        visible = (self.slots, slice(None, self.width))
        return keys[visible].transpose(1, 2), values[visible].transpose(1, 2), self.mask

    def advance(self, length):
        pass
