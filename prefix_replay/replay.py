"""Drive a cache with a workload, and compute the offline optimum for comparison."""
from __future__ import annotations

import heapq
from collections import deque
from collections.abc import Sequence

from .workloads import Request


def replay(cache, requests: Sequence[Request], running: int = 1) -> float:
    """Fraction of prompt blocks served from cache, with `running` requests holding memory.

    Requests are admitted in trace order and finish in the same order. When a request
    does not fit, older ones finish first, like a queue in front of the engine.
    """
    active: deque = deque()
    hits = total = 0
    for req in requests:
        while len(active) >= running or (
                req.session is not None and any(s == req.session for s, _ in active)):
            cache.finish(active.popleft()[1])
        while (got := cache.begin(req)) is None:
            if not active:
                raise ValueError(f"request of {len(req.full)} blocks exceeds the cache")
            cache.finish(active.popleft()[1])
        hits += got[0]
        total += len(req.prompt)
        active.append((req.session, got[1]))
    return hits / total


def belady(requests: Sequence[Request], capacity: int) -> float:
    """Best possible hit ratio for this capacity: evict the block reused furthest ahead.

    Blocks may be dropped right after use, so this bounds every online policy. A block
    is needed no later than its descendants, so breaking ties towards deeper blocks keeps
    the cached set prefix-closed without a separate constraint.
    """
    never = len(requests)
    nxt: dict[int, int] = {}
    future: list[list[int]] = [[] for _ in requests]
    for t in range(len(requests) - 1, -1, -1):
        req = requests[t]
        future[t] = [nxt.get(b, never) for b in req.full]
        for b in req.prompt[:-1]:  # the last prompt block can never count as a hit
            nxt[b] = t
    cached: dict[int, int] = {}  # block -> time of next use
    heap: list[tuple[int, int, int]] = []
    hits = total = 0
    for t, req in enumerate(requests):
        for b in req.prompt[:-1]:
            if b not in cached:
                break
            hits += 1
        total += len(req.prompt)
        for depth, (b, use) in enumerate(zip(req.full, future[t])):
            if use == never:
                cached.pop(b, None)
            else:
                cached[b] = use
                heapq.heappush(heap, (-use, -depth, b))
        while len(cached) > capacity:
            use, _, b = heapq.heappop(heap)
            if cached.get(b) == -use:
                del cached[b]
    return hits / total
