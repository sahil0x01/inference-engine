from model.cuda_decode import pad_decode
from model.paged_cache import PagedKVCache

from engine import model


def test_padding_stays_off_request_pages():
    cache = PagedKVCache(model, capacity=64, page_size=2, num_pages=8)
    cache.reserve(0, 5)
    cache.reserve(1, 3)
    cache.reserve(-1, 1)
    cache.reserve(-2, 1)
    scratch = [cache.tables[-1][0], cache.tables[-2][0]]
    positions, addresses, pointers, pages, lengths = pad_decode(
        cache, scratch, 4, [1, 0, 1], [0, 4, 2]
    )
    assert positions == [0, 4, 2, 1]
    assert pointers == [0, 1, 4, 6, 7]
    assert pages == [3, 0, 1, 2, 3, 4, scratch[1]]
    assert lengths == [1, 1, 1, 2]
    assert addresses[:3] == [6, 4, 8]
    assert addresses[3] == scratch[1] * cache.page_size + 1

    _, addresses, _, _, _ = pad_decode(cache, scratch, 4, [0], [0])
    assert len(set(addresses[1:])) == 3
    assert all(address // cache.page_size in scratch for address in addresses[1:])
    assert addresses[0] // cache.page_size not in scratch
