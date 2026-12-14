from pathlib import Path

import torch
from safetensors.torch import load_file
from torch import nn

from .attention import rotary_factors
from .block import Block
from .config import Qwen3Config
from .rmsnorm import RMSNorm
from .packed import PackedOperations


class Qwen3(nn.Module):
    def __init__(self, config: Qwen3Config):
        super().__init__()
        self.config = config
        self.packed = PackedOperations()
        self.embed_tokens = nn.Embedding(config.vocab_size, config.hidden_size)
        self.layers = nn.ModuleList(Block(config) for _ in range(config.num_hidden_layers))
        self.norm = RMSNorm(config.hidden_size, config.rms_norm_eps)
        self.lm_head = nn.Linear(config.hidden_size, config.vocab_size, bias=False)
        if config.tie_word_embeddings:
            self.lm_head.weight = self.embed_tokens.weight

    @classmethod
    def load(cls, directory, device="cpu", dtype=torch.float32):
        path = Path(directory)
        config = Qwen3Config.from_json(path / "config.json")
        with torch.device("meta"):
            model = cls(config)

        weights = {
            name.removeprefix("model."): tensor
            for name, tensor in load_file(path / "model.safetensors").items()
        }
        if config.tie_word_embeddings:
            weights["lm_head.weight"] = weights["embed_tokens.weight"]
        model.load_state_dict(weights, strict=True, assign=True)
        if config.tie_word_embeddings:
            model.lm_head.weight = model.embed_tokens.weight
        return model.to(device=device, dtype=dtype).eval()

    def forward(self, input_ids, *, last_only=False, last_indices=None, cache=None):
        x = self.embed_tokens(input_ids)
        if cache is None:
            positions = torch.arange(input_ids.size(1), device=x.device).unsqueeze(0)
        else:
            positions = cache.prepare(input_ids, last_indices)
        x = self._layers(x, positions, cache)
        if cache is not None:
            cache.advance(input_ids.size(1))
        if last_indices is not None:
            rows = torch.arange(x.size(0), device=x.device)
            x = x[rows, last_indices].unsqueeze(1)
        elif last_only:
            x = x[:, -1:, :]
        return self.lm_head(self.norm(x))

    def configure_packed_compile(self, backend="inductor"):
        self.packed = PackedOperations(backend)

    def forward_packed(self, input_ids, step):
        ops = self.packed
        hidden, cos, sin = ops.embeddings(input_ids, step.positions, self.embed_tokens.weight, self.config)
        eps = self.config.rms_norm_eps
        for index, layer in enumerate(self.layers):
            attention = layer.self_attn
            query, key, value = ops.qkv(
                hidden, cos, sin, layer.input_layernorm.weight,
                attention.q_proj.weight, attention.k_proj.weight, attention.v_proj.weight,
                attention.q_norm.weight, attention.k_norm.weight, eps, attention.head_dim,
            )
            attended = step.attend(index, query, key, value)
            mlp = layer.mlp
            hidden = ops.mlp(
                hidden, attended, attention.o_proj.weight, layer.post_attention_layernorm.weight,
                mlp.gate_proj.weight, mlp.up_proj.weight, mlp.down_proj.weight, eps,
            )
        return ops.logits(hidden, step.last_indices, self.norm.weight, self.lm_head.weight, eps)

    def _layers(self, x, positions, cache):
        cos, sin = rotary_factors(positions, self.config, x.dtype)
        for index, layer in enumerate(self.layers):
            x = layer(x, cos, sin, cache, index)
        return x
