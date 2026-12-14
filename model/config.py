import json
from dataclasses import dataclass, fields
from pathlib import Path


@dataclass(frozen=True)
class Qwen3Config:
    vocab_size: int
    hidden_size: int
    intermediate_size: int
    num_hidden_layers: int
    num_attention_heads: int
    num_key_value_heads: int
    head_dim: int
    max_position_embeddings: int
    rms_norm_eps: float
    rope_theta: float
    tie_word_embeddings: bool

    @classmethod
    def from_json(cls, path: Path):
        data = json.loads(path.read_text())
        if data["model_type"] != "qwen3" or any(
            data.get(key) for key in ("attention_bias", "rope_scaling", "sliding_window")
        ):
            raise ValueError("Expected a dense Qwen3 checkpoint with standard RoPE")
        return cls(**{field.name: data[field.name] for field in fields(cls)})
