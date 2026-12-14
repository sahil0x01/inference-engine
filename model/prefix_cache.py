from collections import OrderedDict
from hashlib import sha256
from struct import pack

from .paged_cache import PagedKVCache


class PrefixKVCache(PagedKVCache):
    def __init__(self, model, capacity, page_size, num_pages):
        super().__init__(model, capacity, page_size, num_pages)
        self.free = OrderedDict.fromkeys(self.free)
        self.references = [0] * num_pages
        self.page_keys = [None] * num_pages
        self.prefix_index = {}
        self.hit_tokens = 0

    @staticmethod
    def _key(previous, tokens):
        return sha256(previous + pack(f"<{len(tokens)}I", *tokens)).digest()

    def match(self, tokens):
        previous = b""
        matches = []
        for start in range(0, len(tokens) - self.page_size, self.page_size):
            previous = self._key(previous, tokens[start:start + self.page_size])
            page = self.prefix_index.get(previous)
            if page is None:
                break
            matches.append(page)
        return matches

    def attach(self, slot, matches):
        self.tables[slot] = list(matches)
        for page in matches:
            if self.references[page] == 0:
                del self.free[page]
            self.references[page] += 1
        self.hit_tokens += len(matches) * self.page_size

    def reserve(self, slot, length):
        needed = self.missing_pages(slot, length)
        if needed > len(self.free):
            raise RuntimeError("KV page pool exhausted")
        table = self.tables.setdefault(slot, [])
        for _ in range(needed):
            page, _ = self.free.popitem(last=False)
            key = self.page_keys[page]
            if key is not None and self.prefix_index.get(key) == page:
                del self.prefix_index[key]
            self.page_keys[page] = None
            self.references[page] = 1
            table.append(page)

    def publish(self, slot, tokens, start, end):
        table = self.tables[slot]
        first = start // self.page_size
        previous = self.page_keys[table[first - 1]] if first else b""
        for block in range(first, end // self.page_size):
            offset = block * self.page_size
            previous = self._key(previous, tokens[offset:offset + self.page_size])
            page = table[block]
            self.page_keys[page] = previous
            self.prefix_index.setdefault(previous, page)

    def release(self, slot):
        for page in self.tables.pop(slot):
            self.references[page] -= 1
            if self.references[page] == 0:
                self.free[page] = None
