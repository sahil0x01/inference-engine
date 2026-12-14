import pytest
import torch

from continuous_batch import ContinuousBatcher
from engine import generate, model
from model.paged_cache import PagedKVCache


@torch.inference_mode()
def test_page_boundary_with_interleaved_physical_pages():
    cache = PagedKVCache(model, capacity=8, page_size=2, num_pages=4)
    a = torch.tensor([785, 6722, 315, 9625, 374])
    b = torch.tensor([576, 5356])
    cache.reserve(0, 2)
    cache.reserve(1, 2)
    model.forward_packed(torch.cat((a[:2], b)), cache.step([0, 1], [0, 0], [2, 2]))
    cache.reserve(0, 5)
    assert cache.tables == {0: [0, 2, 3], 1: [1]}
    with pytest.raises(RuntimeError, match="exhausted"):
        cache.reserve(1, 3)
    assert cache.tables[1] == [1]
    actual = model.forward_packed(a[2:], cache.step([0], [2], [3]))
    torch.testing.assert_close(actual, model(a[None], last_only=True), atol=2e-4, rtol=1e-4)
    cache.release(0)
    cache.reserve(2, 1)
    assert cache.tables[2] == [0]
    x = torch.tensor([1234])
    actual = model.forward_packed(x, cache.step([2], [0], [1]))
    torch.testing.assert_close(actual, model(x[None], last_only=True), atol=2e-4, rtol=1e-4)


def test_preemption_replays_without_duplicate_output():
    scheduler = ContinuousBatcher(model, 2, 0, capacity=6, token_budget=3, num_pages=3, page_size=2)
    cases = [([785, 6722], 4), ([576, 5356], 3)]
    expected = [generate(torch.tensor([ids]), budget)[0].tolist() for ids, budget in cases]
    requests = [scheduler.submit(ids, budget) for ids, budget in cases]
    events = []
    for _ in range(30):
        events.extend(scheduler.step())
        if not scheduler.active and not scheduler.waiting:
            break
    assert scheduler.preemptions > 0
    for request, tokens in zip(requests, expected):
        assert [event.token_id for event in events if event.request_id == request.request_id] == tokens
        assert request.output == tokens
    assert set(scheduler.cache.free) == {0, 1, 2}
    assert not scheduler.cache.tables


def test_reject_request_that_cannot_finish_in_pool():
    scheduler = ContinuousBatcher(model, 2, 0, capacity=8, num_pages=2, page_size=2)
    with pytest.raises(ValueError, match="cannot fit"):
        scheduler.submit([1, 2, 3], 3)
