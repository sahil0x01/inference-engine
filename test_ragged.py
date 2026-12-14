import torch

from continuous_batch import ContinuousBatcher
from engine import generate, model, tokenizer
from model.ragged import RaggedStep
from model.slot_cache import SlotCache


@torch.inference_mode()
def test_packed_offsets_and_causal_boundaries():
    a = torch.tensor([785, 6722, 315, 9625, 374])
    b = torch.tensor([576, 5356, 596, 2457])
    cache = SlotCache(model, 2, 8)
    model.forward_packed(a[:3], RaggedStep(cache, [1], [0], [3]))
    step = RaggedStep(cache, [1, 0], [3, 0], [2, 4])
    assert step.q_offsets.tolist() == [0, 2, 6]
    assert step.kv_offsets.tolist() == [0, 5, 9]
    assert step.positions.tolist() == [[3, 4, 0, 1, 2, 3]]
    actual = model.forward_packed(torch.cat((a[3:], b)), step)
    expected = torch.cat((model(a[None], last_only=True), model(b[None], last_only=True)))
    torch.testing.assert_close(actual, expected, atol=2e-4, rtol=1e-4)


def test_mixed_tick_and_slot_reuse():
    cases = [("Hi", 4), ("The capital of France is", 2), ("Hello", 3)]
    prompts = [(tokenizer.encode(text), budget) for text, budget in cases]
    batcher = ContinuousBatcher(model, 2, 0, capacity=8, token_budget=3, ragged=True)
    requests = [batcher.submit(prompt, budget) for prompt, budget in prompts]
    first = batcher.step()
    assert [event.request_id for event in first] == [requests[0].request_id]
    events = first + list(batcher.stream())
    for request, (prompt, budget) in zip(requests, prompts):
        expected = generate(torch.tensor([prompt]), budget)[0].tolist()
        assert [e.token_id for e in events if e.request_id == request.request_id] == expected
    assert sorted(batcher.free_slots) == [0, 1]
