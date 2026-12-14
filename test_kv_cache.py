import pytest
import torch

from engine import generate, model, tokenizer
from model.kv_cache import KVCache
from static_batch import StaticBatcher


@torch.inference_mode()
def test_cache_logits_and_capacity():
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
    cache = KVCache(model, 1, ids.size(1) + 3)
    assert cache.keys.shape == (28, 1, 8, 8, 128)
    for step in range(4):
        expected = model(ids, last_only=True)
        inputs = ids if step == 0 else ids[:, -1:]
        actual = model(inputs, last_only=True, cache=cache)
        assert cache.size == ids.size(1)
        torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)
        ids = torch.cat((ids, expected.argmax(-1)), dim=1)
    with pytest.raises(ValueError):
        model(ids[:, -1:], cache=cache)


@torch.inference_mode()
def test_right_padding_does_not_enter_decode():
    ids = torch.tensor([[785, 6722, 315, 9625], [785, 6722, 13, 123]])
    cache = KVCache(model, 2, 6)
    ends = torch.tensor([3, 1])
    logits = model(ids, last_indices=ends, cache=cache)
    sequences = [ids[:1], ids[1:, :2]]
    for step in range(3):
        for row, seq in enumerate(sequences):
            torch.testing.assert_close(
                logits[row:row+1], model(seq, last_only=True), atol=2e-4, rtol=1e-4
            )
        if step < 2:
            tokens = logits.argmax(-1)
            sequences = [torch.cat((seq, tokens[i:i+1]), dim=1) for i, seq in enumerate(sequences)]
            logits = model(tokens, last_only=True, cache=cache)


def test_stream_cache_lifetime():
    scheduler = StaticBatcher(model, 2, tokenizer.pad_token_id, use_cache=True)
    requests = [scheduler.submit(tokenizer.encode(text), n) for text, n in [
        ("Hi", 4), ("The capital of Italy is", 2), ("Once upon a time", 2)
    ]]
    events = list(scheduler.stream())
    assert scheduler.cache is None
    for r in requests:
        expected = generate(torch.tensor([r.prompt]), r.max_new_tokens).tolist()[0]
        assert [e.token_id for e in events if e.request_id == r.request_id] == expected


def test_prefill_then_decode():
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
    expected = generate(ids, 5)
    widths = []
    hook = model.register_forward_pre_hook(lambda _, args: widths.append(args[0].size(1)))
    try:
        assert generate(ids, 0, use_cache=True).shape == (1, 0)
        actual = generate(ids, 5, use_cache=True)
    finally:
        hook.remove()
    assert widths == [5, 1, 1, 1, 1]
    assert torch.equal(actual, expected)


def test_cached_eos_does_not_stop_neighbor():
    france = tokenizer.encode("The capital of France is")
    italy = tokenizer.encode("The capital of Italy is")
    first = generate(torch.tensor([france]), 1).item()
    expected = generate(torch.tensor([italy]), 2).tolist()[0]
    assert first not in expected
    batcher = StaticBatcher(model, 2, tokenizer.pad_token_id, first, use_cache=True)
    short = batcher.submit(france, 3)
    long = batcher.submit(italy, 2)
    initial = batcher.step()
    assert short.finish_reason == "eos"
    assert initial[0].token_id == first
    assert batcher.cache.keys.shape[2] == model.config.num_key_value_heads
    assert [e.request_id for e in batcher.stream()] == [long.request_id]
    assert long.output == expected
    assert batcher.cache is None
