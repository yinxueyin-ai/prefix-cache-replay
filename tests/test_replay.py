import random

import pytest

from prefix_replay.replay import belady, replay
from prefix_replay.sglang_cache import VARIANTS, SGLangDefault, SGLangPython
from prefix_replay.vllm_cache import VLLMCache
from prefix_replay.workloads import Request, rollout


def req(*ids):
    return Request(ids, ids)


def caches(capacity):
    yield "vllm", VLLMCache(capacity)
    yield "sglang-default", SGLangDefault(capacity)
    for v in VARIANTS:
        yield f"sglang-{v}", SGLangPython(capacity, variant=v)


def random_tree(n=300, seed=0):
    """Random branching conversations, with outputs."""
    rng, fresh, out, seen = random.Random(seed), iter(range(1, 10**9)).__next__, [], [()]
    for _ in range(n):
        base = rng.choice(seen[-30:])
        base = base[:rng.randint(0, len(base))]
        prompt = base + tuple(fresh() for _ in range(rng.randint(1, 5)))
        full = prompt + tuple(fresh() for _ in range(rng.randint(0, 4)))
        full = full[:40]
        prompt = prompt[:40]
        seen.append(full)
        out.append(Request(prompt, full))
    return out


def ideal(reqs):
    """Hit ratio of an infinite cache, straight from the definition."""
    seen, hits = set(), 0
    for r in reqs:
        for b in r.prompt[:-1]:
            if b not in seen:
                break
            hits += 1
        seen.update(r.full)
    return hits / sum(len(r.prompt) for r in reqs)


@pytest.mark.parametrize("seed", range(3))
def test_everything_agrees_when_memory_is_unlimited(seed):
    reqs = random_tree(seed=seed)
    want = ideal(reqs)
    assert belady(reqs, 10**6) == pytest.approx(want)
    for name, c in caches(10**4):
        assert replay(c, reqs) == pytest.approx(want), name


@pytest.mark.parametrize("seed", range(3))
@pytest.mark.parametrize("capacity", [45, 80, 200])
def test_belady_is_an_upper_bound(seed, capacity):
    reqs = random_tree(seed=seed)
    best = belady(reqs, capacity)
    for running in (1, 3):
        for name, c in caches(capacity):
            assert replay(c, reqs, running) <= best + 1e-12, name


def test_belady_matches_brute_force_on_small_cases():
    """Exhaustive search over every prefix-closed cache content after every request."""
    from itertools import combinations

    def brute(reqs, cap):
        states = {frozenset(): 0}
        for r in reqs:
            new = {}
            for s, h in states.items():
                n = 0
                for b in r.prompt[:-1]:
                    if b not in s:
                        break
                    n += 1
                pool = s | set(r.full)
                for size in range(min(cap, len(pool)) + 1):
                    for keep in combinations(sorted(pool), size):
                        k = frozenset(keep)
                        new[k] = max(new.get(k, -1), h + n)
            states = new
        return max(states.values()) / sum(len(r.prompt) for r in reqs)

    for seed in range(6):
        rng = random.Random(seed)
        paths = [(1, 2, 3), (1, 2, 4), (1, 5, 6), (7, 8, 9), (7, 8, 10)]
        reqs = [req(*rng.choice(paths)) for _ in range(7)]
        assert belady(reqs, 3) == pytest.approx(brute(reqs, 3))


def test_upstream_evicts_a_whole_leaf_but_partial_does_not():
    a, b = req(*range(1, 9)), req(*range(11, 14))  # 8 + 3 blocks, one too many for 10
    for variant, left in (("", 0), ("partial", 5)):
        c = SGLangPython(10, variant=variant)
        replay(c, [a, b])
        assert c.begin(req(*range(1, 7)))[0] == left, variant


def test_memory_is_never_exceeded():
    reqs = random_tree(seed=5)
    for variant in VARIANTS:
        c = SGLangPython(60, variant=variant)
        for r in reqs:
            _, h = c.begin(r)
            assert c._used() <= 60
            c.finish(h)
            assert c._used() == c.tree.total_size() <= 60
            assert c.in_flight == 0 and c.tree.protected_size_ == 0


def test_rollout_shares_prompts_and_extends_history():
    reqs = rollout(concurrency=4, prompts=2, samples=3, seed=1)
    firsts = {r.prompt for r in reqs if not any(r.prompt[:len(o.full)] == o.full for o in reqs)}
    assert len(firsts) == 2
    assert all(r.full[:len(r.prompt)] == r.prompt for r in reqs)


def test_next_turn_waits_for_the_previous_one():
    """With ample memory every turn must hit its whole history, however many run at once."""
    for concurrency in (2, 8, 32):
        reqs = rollout(concurrency, prompts=4, samples=8)
        for name, c in caches(10**5):
            assert replay(c, reqs, running=8) == pytest.approx(ideal(reqs)), name


@pytest.mark.parametrize("policy", ["lru", "lfu", "slru"])
@pytest.mark.parametrize("seed", range(3))
def test_both_sglang_trees_give_the_same_hits(policy, seed):
    reqs = random_tree(seed=seed)
    for capacity in (45, 80, 200):
        a = replay(SGLangDefault(capacity, policy), reqs)
        assert a == pytest.approx(replay(SGLangPython(capacity, policy), reqs), abs=0), capacity


def test_default_tree_leaks_no_blocks():
    c = SGLangDefault(60)
    for r in random_tree(seed=5):
        c.finish(c.begin(r)[1])
        assert c.pool.available_size() + c.tree.evictable_size() == 60
        assert c.tree.protected_size() == 0
