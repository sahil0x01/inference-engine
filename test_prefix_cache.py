import torch

from continuous_batch import ContinuousBatcher
from engine import generate, model
from model.prefix_cache import PrefixKVCache


def test_reference_counts_and_eviction():
    cache = PrefixKVCache(model, capacity=8, page_size=2, num_pages=3)
    tokens = (10, 11, 12, 13, 14)
    cache.reserve(0, len(tokens))
    cache.publish(0, tokens, 0, 3)
    assert cache.match(tokens) == [0]
    cache.publish(0, tokens, 3, len(tokens))
    assert cache.match(tokens) == [0, 1]
    assert cache.match((20, 21, 12, 13, 14)) == []
    assert cache.match((10, 11, 12, 13)) == [0]

    cache.attach(1, cache.match(tokens))
    assert cache.references == [2, 2, 1]
    cache.release(0)
    assert list(cache.free) == [2]
    cache.reserve(2, 1)
    assert cache.tables[2] == [2]
    cache.release(1)
    assert cache.match(tokens) == [0, 1]
    cache.reserve(2, 3)
    assert cache.tables[2] == [2, 0]
    assert cache.match(tokens) == []
    cache.release(2)
    assert cache.references == [0, 0, 0]


def test_warm_prefix_outputs_match_independent_generation():
    scheduler = ContinuousBatcher(
        model, 2, 0, capacity=12, token_budget=4, page_size=2, num_pages=12, prefix_cache=True
    )
    prefix = [785, 6722, 315, 9625]
    seed = scheduler.submit([*prefix, 374], 1)
    list(scheduler.stream())
    assert len(seed.output) == 1

    prompts = [[*prefix, 374], [*prefix, 572], prefix]
    requests = [scheduler.submit(prompt, 3) for prompt in prompts]
    scheduler.step()
    assert scheduler.cache.tables[0][:2] == scheduler.cache.tables[1][:2]
    assert all(scheduler.cache.references[page] == 2 for page in scheduler.cache.tables[0][:2])
    list(scheduler.stream())
    assert scheduler.cache.hit_tokens >= 10
    for prompt, request in zip(prompts, requests):
        assert request.output == generate(torch.tensor([prompt]), 3)[0].tolist()
    assert not any(scheduler.cache.references)


def test_prefix_cache_with_preemption_and_replay():
    scheduler = ContinuousBatcher(
        model, 2, 0, capacity=8, token_budget=3, page_size=2, num_pages=3, prefix_cache=True
    )
    prompts = [[785, 6722], [576, 5356]]
    requests = [scheduler.submit(prompt, 4) for prompt in prompts]
    all_events = []
    for _ in range(30):
        all_events.extend(scheduler.step())
        if not scheduler.waiting and not scheduler.active:
            break
    assert scheduler.preemptions
    for prompt, request in zip(prompts, requests):
        expected = generate(torch.tensor([prompt]), 4)[0].tolist()
        assert [e.token_id for e in all_events if e.request_id == request.request_id] == expected
    assert not scheduler.cache.tables
    assert list(scheduler.cache.references) == [0, 0, 0]
