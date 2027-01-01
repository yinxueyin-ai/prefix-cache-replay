"""SGLang's own prefix caches behind a begin/finish interface.

SGLang 1.0.1 contains two radix trees:

* `UnifiedRadixCache` is what the server builds for ordinary models, with its tree core
  in Rust. `SGLangDefault` drives it together with SGLang's real block allocator.
* `RadixCache` is the older pure-Python tree. `SGLangPython` drives it, because there the
  two variants below fit in a few lines. The tests check that both trees give the same
  hits under LRU, so what the variants change also says something about the default.
"""
from __future__ import annotations

import heapq
import time
from array import array

import torch
from sglang.srt.mem_cache.allocator import TokenToKVPoolAllocator
from sglang.srt.mem_cache.base_prefix_cache import (
    EvictParams,
    EvictResult,
    InsertParams,
    MatchPrefixParams,
)
from sglang.srt.mem_cache.cache_init_params import CacheInitParams
from sglang.srt.mem_cache.kv.plan import TREE_TOKEN, TreeSlot
from sglang.srt.mem_cache.radix_cache import RadixCache, RadixKey
from sglang.srt.mem_cache.unified_cache.component_type import ComponentType
from sglang.srt.mem_cache.unified_radix_cache import UnifiedRadixCache

from .workloads import Request


def _key(blocks) -> RadixKey:
    return RadixKey(token_ids=array("q", blocks), extra_key=None)


class SGLangDefault:
    def __init__(self, capacity: int, policy: str = "lru", config: dict | None = None):
        self.pool = TokenToKVPoolAllocator(
            size=capacity, dtype=torch.float16, device="cpu", kvcache=None, need_sort=False)
        self.tree = UnifiedRadixCache(CacheInitParams(
            disable=False, req_to_token_pool=None, token_to_kv_pool_allocator=self.pool,
            page_size=1, eviction_policy=policy, eviction_policy_config=config,
            tree_slots=(TreeSlot(component=ComponentType.FULL.name, family=TREE_TOKEN),)))

    def begin(self, req: Request):
        """Look up the prompt and allocate memory. None if it does not fit right now."""
        # The last block is always recomputed: the engine needs logits to sample from.
        match = self.tree.match_prefix(MatchPrefixParams(key=_key(req.prompt[:-1])))
        hit, node = match.device_prefix_len, match.last_device_node
        lock = self.tree.inc_lock_ref(node)
        need = len(req.full) - hit
        short = need - self.pool.available_size()
        if short > self.tree.evictable_size():
            self.tree.dec_lock_ref(node, lock.to_dec_params())
            return None
        if short > 0:
            self.tree.evict(EvictParams(num_tokens=short))
        # The tree ignores values of the part it already holds, so zeros stand in for it.
        row = torch.cat([torch.zeros(hit, dtype=torch.int64), self.pool.alloc(need).long()])
        # After prefill SGLang publishes the prompt, so others can share it immediately.
        leaf = self._insert(req.prompt, row, owned_from=hit, inserted=0)
        new_lock = self.tree.inc_lock_ref(leaf)
        self.tree.dec_lock_ref(node, lock.to_dec_params())
        return hit, (req, row, leaf, new_lock)

    def finish(self, handle) -> None:
        req, row, leaf, lock = handle
        self._insert(req.full, row, owned_from=len(req.prompt), inserted=len(req.prompt))
        self.tree.dec_lock_ref(leaf, lock.to_dec_params())

    def _insert(self, blocks, row, owned_from: int, inserted: int):
        # The tree frees blocks from `prev_prefix_len` on that it turns out to hold already.
        return self.tree.insert(InsertParams(
            key=_key(blocks), value=row[:len(blocks)], prev_prefix_len=owned_from,
            inserted_len=inserted)).last_device_node


class _Allocator:
    """RadixCache hands evicted KV back to this; the replay only needs the count."""

    page_size = 1
    device = "cpu"

    def free_segment(self, value, start_pos: int = 0) -> None:
        pass


class PartialEvict:
    """Variant 1: free only what is needed from the tail of a leaf, not the whole leaf."""

    def evict(self, params: EvictParams) -> EvictResult:
        heap = [(self.eviction_strategy.get_priority(n), n) for n in self.evictable_leaves]
        heapq.heapify(heap)
        freed = 0
        while freed < params.num_tokens and heap:
            _, leaf = heapq.heappop(heap)
            surplus = len(leaf.key) - (params.num_tokens - freed)
            if surplus > 0:
                head = self._split_node(leaf.key, leaf, surplus)  # leaf is now the tail
                head.last_access_time = leaf.last_access_time
                head.creation_time = leaf.creation_time
            self.token_to_kv_pool_allocator.free_segment(leaf.value, start_pos=0)
            freed += len(leaf.value)
            self._delete_leaf(leaf)
            parent = leaf.parent
            if not parent.children and parent.lock_ref == 0:
                heapq.heappush(heap, (self.eviction_strategy.get_priority(parent), parent))
            self.kv_events.record_remove(leaf)
        return EvictResult(num_tokens_evicted=freed)


class StaleTail:
    """Variant 2: when a lookup ends inside a node, leave the unmatched tail's age alone.

    Upstream stamps the node before splitting it, so the part that did *not* match is
    marked as just used as well.
    """

    def _match_prefix_helper(self, node, key):
        now = time.monotonic()
        node.last_access_time = now
        value = []
        while len(key) > 0:
            child = node.children.get(key.child_key(self.page_size))
            if child is None:
                break
            matched = child.key.match(key, page_size=self.page_size)
            if matched < len(child.key):
                head = self._split_node(child.key, child, matched)
                head.last_access_time = now
                value.append(head.value)
                return value, head
            child.last_access_time = now
            value.append(child.value)
            node, key = child, key[matched:]
        return value, node


class _Partial(PartialEvict, RadixCache):
    pass


class _Stale(StaleTail, RadixCache):
    pass


class _Both(PartialEvict, StaleTail, RadixCache):
    pass


VARIANTS = {"": RadixCache, "partial": _Partial, "stale": _Stale, "both": _Both}


class SGLangPython:
    def __init__(self, capacity: int, policy: str = "lru", variant: str = ""):
        self.capacity = capacity
        self.tree = VARIANTS[variant](CacheInitParams(
            disable=False, req_to_token_pool=None, token_to_kv_pool_allocator=_Allocator(),
            page_size=1, eviction_policy=policy))
        self.in_flight = 0  # blocks held by running requests but not yet in the tree
        self.evicted = 0

    def _used(self) -> int:
        return self.tree.evictable_size_ + self.tree.protected_size_ + self.in_flight

    def begin(self, req: Request):
        """Look up the prompt and reserve memory. None if it does not fit right now."""
        # The last block is always recomputed: the engine needs logits to sample from.
        key = _key(req.prompt[:-1])
        match = self.tree.match_prefix(MatchPrefixParams(key=key))
        node, hit = match.last_device_node, match.device_prefix_len
        self.tree.inc_lock_ref(node)
        need = len(req.full) - hit
        short = self._used() + need - self.capacity
        if short > self.tree.evictable_size():
            self.tree.dec_lock_ref(node)
            return None
        if short > 0:
            self.evicted += self.tree.evict(EvictParams(num_tokens=short)).num_tokens_evicted
        # After prefill SGLang publishes the prompt, so others can share it immediately.
        size = self.tree.evictable_size_ + self.tree.protected_size_
        prompt = _key(req.prompt)
        ins = self.tree.insert(InsertParams(key=prompt))
        self.tree.inc_lock_ref(ins.last_device_node)
        self.tree.dec_lock_ref(node)
        added = self.tree.evictable_size_ + self.tree.protected_size_ - size
        rest = need - added
        self.in_flight += rest
        return hit, (req, ins.last_device_node, len(req.prompt), rest)

    def finish(self, handle) -> None:
        req, node, inserted, rest = handle
        full = _key(req.full)
        self.tree.insert(InsertParams(key=full, inserted_len=inserted))
        self.tree.dec_lock_ref(node)
        self.in_flight -= rest
