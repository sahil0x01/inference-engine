import pytest
import torch

from continuous_batch import ContinuousBatcher
from engine import generate, model, tokenizer
from model.slot_cache import SlotCache


@torch.inference_mode()
def test_resumed_chunks_match_full_causal_logits():
    ids = torch.tensor([[785, 6722, 315, 9625, 374], [576, 5356, 596, 2457, 13]])
    cache = SlotCache(model, 2, 5)
    initial = torch.stack((ids[0, :3], torch.tensor([576, 5356, 0])))
    model(initial, cache=cache.step([0, 1], [3, 2], decoding=False))
    final = torch.stack((torch.cat((ids[0, 3:], torch.zeros(1, dtype=torch.long))), ids[1, 2:]))
    actual = model(final, cache=cache.step([0, 1], [2, 3], decoding=False, starts=[3, 2]))
    expected = model(ids)
    torch.testing.assert_close(actual[0, :2], expected[0, 3:], atol=2e-4, rtol=1e-4)
    torch.testing.assert_close(actual[1], expected[1, 2:], atol=2e-4, rtol=1e-4)


def test_scheduler_budget_decode_priority_and_first_token():
    short = tokenizer.encode("Hi")
    long = tokenizer.encode("The capital of France is")
    expected_short = generate(torch.tensor([short]), 5)[0].tolist()
    expected_long = generate(torch.tensor([long]), 2)[0].tolist()
    scheduler = ContinuousBatcher(model, 2, tokenizer.pad_token_id, capacity=8, token_budget=3)
    first = scheduler.submit(short, 5)
    assert [event.request_id for event in scheduler.step()] == [first.request_id]
    second = scheduler.submit(long, 2)
    for offset in (2, 4):
        assert [event.request_id for event in scheduler.step()] == [first.request_id]
        assert list(scheduler.prefill_offsets.values()) == [offset]
        assert not second.output
    assert [event.request_id for event in scheduler.step()] == [first.request_id, second.request_id]
    list(scheduler.stream())
    assert first.output == expected_short
    assert second.output == expected_long
    assert not scheduler.prefill_offsets


def test_budget_covers_decoding_slots():
    with pytest.raises(ValueError, match="decode token per slot"):
        ContinuousBatcher(model, 2, 0, capacity=8, token_budget=1)
