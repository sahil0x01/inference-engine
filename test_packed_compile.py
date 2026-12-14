import torch

from model.config import Qwen3Config
from model.paged_cache import PagedKVCache
from model.qwen import Qwen3


@torch.inference_mode()
def test_compiled_packed_steps_match_eager_and_keep_weights():
    rng = torch.Generator().manual_seed(7)
    model = Qwen3(Qwen3Config(32, 16, 32, 2, 4, 2, 4, 16, 1e-6, 10000, True)).eval()
    ids = torch.randint(32, (7,), generator=rng)

    def run():
        cache = PagedKVCache(model, capacity=16, page_size=2, num_pages=8)
        cache.reserve(0, 5)
        cache.reserve(1, 2)
        prefill = model.forward_packed(ids[:4], cache.step([0, 1], [0, 0], [3, 1]))
        mixed = model.forward_packed(ids[4:], cache.step([0, 1], [3, 1], [2, 1]))
        return prefill, mixed, cache.keys, cache.values

    expected = run()
    model.configure_packed_compile(backend="eager")
    for actual, reference in zip(run(), expected):
        torch.testing.assert_close(actual, reference)
    assert model.lm_head.weight is model.embed_tokens.weight
