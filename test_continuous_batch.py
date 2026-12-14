import pytest
import torch

from continuous_batch import ContinuousBatcher
from engine import generate, model, tokenizer


def test_refill_with_shorter_prompt_while_neighbor_decodes():
    ids = tokenizer.encode("The capital of France is")
    neighbor = tokenizer.encode("Write a poem about")
    replacement = tokenizer.encode("Hi")
    expected = [
        generate(torch.tensor([prompt]), limit).tolist()[0]
        for prompt, limit in [(ids, 1), (neighbor, 5), (replacement, 3)]
    ]

    scheduler = ContinuousBatcher(model, 2, tokenizer.pad_token_id, capacity=16)
    requests = [scheduler.submit(prompt, limit) for prompt, limit in [(ids, 1), (neighbor, 5)]]
    first = scheduler.step()
    assert first[0].finish_reason == "length"
    requests.append(scheduler.submit(replacement, 3))
    second = scheduler.step()
    assert [event.request_id for event in second] == [requests[1].request_id, requests[2].request_id]
    assert scheduler.active[0] is requests[2]
    list(scheduler.stream())
    assert [request.output for request in requests] == expected
    assert sorted(scheduler.free_slots) == [0, 1]


def test_eos_releases_slot_and_capacity_is_checked():
    prompt = tokenizer.encode("The capital of France is")
    eos = generate(torch.tensor([prompt]), 1).item()
    scheduler = ContinuousBatcher(model, 1, tokenizer.pad_token_id, eos, capacity=8)
    assert scheduler.submit(prompt, 0).finish_reason == "length"
    with pytest.raises(ValueError, match="capacity"):
        scheduler.submit(prompt, 5)
    request = scheduler.submit(prompt, 4)
    event, = scheduler.step()
    assert (event.token_id, event.finish_reason) == (eos, "eos")
    assert request.output == [eos]
    assert list(scheduler.free_slots) == [0]
