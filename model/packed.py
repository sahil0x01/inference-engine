import torch
from torch.nn import functional as F

from .attention import rotary_factors, rotate
from .rmsnorm import rms_norm


def packed_embeddings(ids, positions, weight, config):
    hidden = F.embedding(ids, weight)
    cos, sin = rotary_factors(positions, config, hidden.dtype)
    return hidden, cos[0, 0, :, None, :], sin[0, 0, :, None, :]


def packed_qkv(hidden, cos, sin, norm, q, k, v, q_norm, k_norm, eps, head_dim):
    hidden = rms_norm(hidden, norm, eps)
    shape = (hidden.size(0), -1, head_dim)
    query = rms_norm(F.linear(hidden, q).view(shape), q_norm, eps)
    key = rms_norm(F.linear(hidden, k).view(shape), k_norm, eps)
    value = F.linear(hidden, v).view(shape)
    return rotate(query, cos, sin), rotate(key, cos, sin), value


def packed_mlp(hidden, attended, out, norm, gate, up, down, eps):
    hidden = hidden + F.linear(attended.flatten(1), out)
    normalized = rms_norm(hidden, norm, eps)
    gated = F.silu(F.linear(normalized, gate)) * F.linear(normalized, up)
    return hidden + F.linear(gated, down)


def packed_logits(hidden, last_indices, norm, head, eps):
    return F.linear(rms_norm(hidden[last_indices], norm, eps), head).unsqueeze(1)


class PackedOperations:
    def __init__(self, backend=None):
        def prepare(operation):
            if backend is None:
                return operation
            options = {"triton.cudagraphs": False} if backend == "inductor" else None
            return torch.compile(operation, backend=backend, dynamic=True, fullgraph=True, options=options)

        self.embeddings = prepare(packed_embeddings)
        self.qkv = prepare(packed_qkv)
        self.mlp = prepare(packed_mlp)
        self.logits = prepare(packed_logits)
