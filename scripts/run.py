"""Run every configuration in parallel and write one JSON line per result."""
from __future__ import annotations

import argparse
import json
import os
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

os.environ.setdefault("OMP_NUM_THREADS", "1")

TRACES = ("conversation", "toolagent", "synthetic")
TRACE_CAPACITY = (512, 1024, 2048, 4096, 8192, 16384, 32768)  # blocks of 512 tokens
ROLLOUT_CAPACITY = (4096, 8192, 16384)                        # blocks of 64 tokens
CONCURRENCY = (16, 32, 64, 128, 256)
# sglang-*: the default cache. py-*: the pure-Python tree, unchanged or with a variant.
SYSTEMS = ("vllm", "sglang-lru", "sglang-lfu", "sglang-slru",
           "py-", "py-partial", "py-stale", "py-both", "belady")


def run(job: dict) -> dict:
    from prefix_replay.replay import belady, replay
    from prefix_replay.workloads import mooncake, rollout

    if job["workload"] == "rollout":
        reqs = rollout(job["concurrency"], running=job["running"], seed=job["seed"])
    else:
        reqs = mooncake(job["workload"])
    cap, system = job["capacity"], job["system"]
    start = time.perf_counter()
    if system == "belady":
        ratio = belady(reqs, cap)
    elif system == "vllm":
        from prefix_replay.vllm_cache import VLLMCache
        ratio = replay(VLLMCache(cap), reqs, job["running"])
    else:
        from prefix_replay.sglang_cache import SGLangDefault, SGLangPython
        tree, option = system.split("-")
        cache = (SGLangDefault(cap, policy=option) if tree == "sglang"
                 else SGLangPython(cap, variant=option))
        ratio = replay(cache, reqs, job["running"])
    return {**job, "hit_ratio": ratio, "seconds": round(time.perf_counter() - start, 2)}


def jobs(part: str):
    if part == "traces":
        for w in TRACES:
            for c in TRACE_CAPACITY:
                for s in SYSTEMS:
                    yield dict(workload=w, capacity=c, system=s, running=1)
    elif part == "running":  # does holding memory for many running requests change the picture?
        for w in TRACES[:2]:
            for c in (2048, 8192):
                for s in ("vllm", "sglang-lru", "py-both"):
                    for r in (8, 32):
                        yield dict(workload=w, capacity=c, system=s, running=r)
    else:
        for seed in range(5):
            for n in CONCURRENCY:
                for c in ROLLOUT_CAPACITY:
                    for s in ("vllm", "sglang-lru", "belady"):
                        yield dict(workload="rollout", concurrency=n, seed=seed, capacity=c,
                                   system=s, running=min(8, n))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("part", choices=("traces", "running", "rollout"))
    ap.add_argument("--workers", type=int, default=os.cpu_count())
    ap.add_argument("--out", type=Path)
    args = ap.parse_args()
    out = args.out or Path("results") / f"{args.part}.jsonl"
    todo = list(jobs(args.part))
    with ProcessPoolExecutor(args.workers) as pool, out.open("w") as f:
        for i, done in enumerate(as_completed([pool.submit(run, j) for j in todo]), 1):
            f.write(json.dumps(done.result(), sort_keys=True) + "\n")
            f.flush()
            if i % 20 == 0:
                print(f"{i}/{len(todo)}", flush=True)
    out.write_text("".join(sorted(out.read_text().splitlines(keepends=True))))


if __name__ == "__main__":
    main()
