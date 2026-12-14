import pytest
import torch

from engine import generate, model, tokenizer
from static_batch import StaticBatcher


def test_mixed_batch_matches_individual_generation():
    batcher = StaticBatcher(model, 3, tokenizer.pad_token_id, tokenizer.eos_token_id)
    cases = [("Hi", 4), ("The capital of France is", 2), ("Write a poem", 3)]
    requests = [batcher.submit(tokenizer.encode(text), limit) for text, limit in cases]
    events = list(batcher.stream())
    for r in requests:
        expected = generate(torch.tensor([r.prompt]), r.max_new_tokens)[0].tolist()
        streamed = [event.token_id for event in events if event.request_id == r.request_id]
        assert streamed == r.output == expected


class ScriptedModel:
    def __init__(self):
        self.embed_tokens = torch.nn.Embedding(10, 1)
        self.inputs = []

    def __call__(self, ids, *, last_only, last_indices):
        self.inputs.append(ids.tolist())
        last = ids[:, -1] if last_indices is None else ids[torch.arange(len(ids)), last_indices]
        return torch.nn.functional.one_hot((last + 1) % 10, 10).float().unsqueeze(1)


def test_static_slots_and_eos():
    scripted = ScriptedModel()
    batcher = StaticBatcher(scripted, 2, pad_token_id=0, eos_token_id=9)
    a = batcher.submit([8], 5)
    b = batcher.submit([1, 2, 3], 3)
    first = batcher.step()
    assert scripted.inputs[0] == [[8, 0, 0], [1, 2, 3]]
    assert first[0].finish_reason == "eos"
    c = batcher.submit([5], 1)
    assert [e.request_id for e in batcher.stream()] == [b.request_id, b.request_id, c.request_id]
    assert [len(batch) for batch in scripted.inputs] == [2, 2, 2, 1]
    assert a.output == [9]
    assert b.output == [4, 5, 6] and b.finish_reason == "length"
    assert c.output == [6]
    assert batcher.step() == []


def test_zero_budget_and_invalid_input():
    batcher = StaticBatcher(ScriptedModel(), 1, pad_token_id=0)
    assert batcher.submit([1], 0).finish_reason == "length"
    assert list(batcher.stream()) == []
    with pytest.raises(ValueError):
        batcher.submit([], 1)
    with pytest.raises(ValueError):
        batcher.submit([1], -1)
    with pytest.raises(ValueError):
        StaticBatcher(model, 0, pad_token_id=0)
