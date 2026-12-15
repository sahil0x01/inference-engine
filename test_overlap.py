import torch

from continuous_batch import ContinuousBatcher
from engine import generate, model
from overlap_batch import OverlapBatcher


def test_in_flight_eos_keeps_pages_until_extra_step_retires():
    prompt = [785, 6722, 315, 9625, 374]
    eos = generate(torch.tensor([prompt]), 1).item()
    scheduler = OverlapBatcher(
        model, 1, 0, (eos + 1, eos), capacity=12, num_pages=5, page_size=2, prefix_cache=True
    )
    request = scheduler.submit(prompt, 4)
    assert scheduler.step() == []
    first, = scheduler.step()
    assert first.finish_reason == "eos"
    assert scheduler.active[0] is request
    assert scheduler.pending is not None
    assert 0 in scheduler.cache.tables
    assert scheduler.step() == []
    assert scheduler.discarded_tokens == 1
    assert request.output == [eos]
    assert not scheduler.cache.tables and not scheduler.active
    assert len(scheduler.cache.free) == 5


def test_overlap_mixed_steps_match_sync_under_page_pressure():
    cases = [([785, 6722], 4), ([576, 5356], 3), ([785, 6722, 315], 2)]
    outputs = []
    for scheduler_type in (ContinuousBatcher, OverlapBatcher):
        scheduler = scheduler_type(
            model, 2, 0, capacity=6, num_pages=3, page_size=2, token_budget=3, prefix_cache=True
        )
        requests = [scheduler.submit(ids, budget) for ids, budget in cases]
        events = []
        for _ in range(40):
            events.extend(scheduler.step())
            if not scheduler.waiting and not scheduler.active:
                break
        assert len(events) == sum(budget for _, budget in cases)
        assert not scheduler.cache.tables
        assert len(scheduler.cache.free) == 3
        outputs.append([r.output for r in requests])
        if isinstance(scheduler, OverlapBatcher):
            assert scheduler.overlapped_steps > 0
            assert scheduler.preemptions > 0
            assert scheduler.discarded_tokens == 0
            assert scheduler.pending is None
    assert outputs[0] == outputs[1]
