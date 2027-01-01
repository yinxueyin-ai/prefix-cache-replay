"""vLLM's own BlockPool behind the same begin/finish interface."""
from __future__ import annotations

from types import SimpleNamespace

from vllm.v1.core.block_pool import BlockPool

from .workloads import Request


def _hash(block: int) -> bytes:
    # Trace ids already identify a block together with everything before it.
    return block.to_bytes(32, "big")


class VLLMCache:
    def __init__(self, capacity: int):
        # One block of the pool is vLLM's null block and never holds data.
        self.pool = BlockPool(capacity + 1, enable_caching=True, hash_block_size=1)

    def begin(self, req: Request):
        hits = []
        for b in req.prompt[:-1]:  # the last block is always recomputed
            cached = self.pool.get_cached_block(_hash(b), [0])
            if cached is None:
                break
            hits += cached
        idle = sum(b.ref_cnt == 0 for b in hits)
        need = len(req.full) - len(hits)
        if need > self.pool.get_num_free_blocks() - idle:
            return None
        self.pool.touch(hits)
        blocks = hits + self.pool.get_new_blocks(need)
        self._publish(req, blocks, len(hits), len(req.prompt))
        return len(hits), (req, blocks)

    def finish(self, handle) -> None:
        req, blocks = handle
        self._publish(req, blocks, len(req.prompt), len(req.full))
        self.pool.free_blocks(reversed(blocks))  # tail first, as KVCacheManager.free does

    def _publish(self, req: Request, blocks, start: int, end: int) -> None:
        hashed = SimpleNamespace(block_hashes=[_hash(b) for b in req.full])
        self.pool.cache_full_blocks(hashed, blocks, start, end, block_size=1, kv_cache_group_id=0)
        self.pool.new_step_starts()
