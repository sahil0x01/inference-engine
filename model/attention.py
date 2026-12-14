import torch
from torch import nn
from torch.nn import functional as F

from .ragged import RaggedStep
from .rmsnorm import RMSNorm


def rotary_factors(positions, config, dtype):
    dims = torch.arange(0, config.head_dim, 2, device=positions.device).float()
    frequencies = 1.0 / (config.rope_theta ** (dims / config.head_dim))
    angles = positions.float().unsqueeze(-1) * frequencies
    angles = torch.cat((angles, angles), dim=-1).unsqueeze(1)
    return angles.cos().to(dtype), angles.sin().to(dtype)


def rotate(x, cos, sin):
    left, right = x.chunk(2, dim=-1)
    return x * cos + torch.cat((-right, left), dim=-1) * sin


class GroupedQueryAttention(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.head_dim = config.head_dim
        self.groups = config.num_attention_heads // config.num_key_value_heads
        width = config.hidden_size
        q_width = config.num_attention_heads * self.head_dim
        kv_width = config.num_key_value_heads * self.head_dim
        self.q_proj = nn.Linear(width, q_width, bias=False)
        self.k_proj = nn.Linear(width, kv_width, bias=False)
        self.v_proj = nn.Linear(width, kv_width, bias=False)
        self.o_proj = nn.Linear(q_width, width, bias=False)
        self.q_norm = RMSNorm(self.head_dim, config.rms_norm_eps)
        self.k_norm = RMSNorm(self.head_dim, config.rms_norm_eps)

    def forward(self, x, cos, sin, cache=None, layer=0):
        batch, length, _ = x.shape
        shape = (batch, length, -1, self.head_dim)
        q = self.q_norm(self.q_proj(x).view(shape)).transpose(1, 2)
        k = self.k_norm(self.k_proj(x).view(shape)).transpose(1, 2)
        v = self.v_proj(x).view(shape).transpose(1, 2)
        q = rotate(q, cos, sin)
        k = rotate(k, cos, sin)
        if isinstance(cache, RaggedStep):
            packed = [tensor[0].transpose(0, 1).contiguous() for tensor in (q, k, v)]
            out = cache.attend(layer, *packed)
            return self.o_proj(out.reshape(1, length, -1))
        decoding = cache is not None and cache.decoding
        mask = None
        if cache is not None:
            k, v, mask = cache.write(layer, k, v)
        native_gqa = decoding and q.is_cuda and mask is None
        if not native_gqa:
            k = k.repeat_interleave(self.groups, dim=1)
            v = v.repeat_interleave(self.groups, dim=1)
        out = F.scaled_dot_product_attention(
            q, k, v, attn_mask=mask, is_causal=not decoding and mask is None, enable_gqa=native_gqa
        )
        return self.o_proj(out.transpose(1, 2).reshape(batch, length, -1))
