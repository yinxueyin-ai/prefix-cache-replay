"""Workloads. A request is a list of block ids; equal ids mean equal token prefixes."""
from __future__ import annotations

import json
import random
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MOONCAKE = ("https://raw.githubusercontent.com/kvcache-ai/Mooncake/main/"
            "FAST25-release/traces/{}_trace.jsonl")
MOONCAKE_BLOCK = 512  # tokens per block id in the published traces
ROLLOUT_BLOCK = 64


@dataclass(frozen=True)
class Request:
    prompt: tuple[int, ...]  # blocks looked up in the cache
    full: tuple[int, ...]    # blocks left in the cache afterwards (prompt + output)
    session: int | None = None  # a session's next turn cannot start before this one ends


def mooncake(name: str, data: Path = Path("data")) -> list[Request]:
    """Real production trace (conversation | toolagent) or Mooncake's synthetic one.

    Only prompt hashes are published, so generated tokens are not inserted.
    """
    path = data / f"{name}_trace.jsonl"
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        urllib.request.urlretrieve(MOONCAKE.format(name), path)
    with path.open() as f:
        ids = [tuple(json.loads(line)["hash_ids"]) for line in f]
    return [Request(i, i) for i in ids]


def rollout(concurrency: int, prompts: int = 32, samples: int = 8, max_turns: int = 16,
            running: int = 8, seed: int = 0) -> list[Request]:
    """SYNTHETIC multi-turn RL rollout, shaped like one slime rollout step.

    `prompts` x `samples` trajectories (slime's example scripts mostly use 32 x 8, its
    retool example allows 16 turns). At most `concurrency` trajectories are open at once:
    slime holds its semaphore for a whole trajectory, not for a single turn. Each turn
    re-sends the full history. slime flushes the cache when weights are updated, so one
    step starting from an empty cache is the natural unit.

    Lengths are assumptions, not measurements: prompt 256-1024 tokens, then per turn
    128-1024 generated and 64-512 tool tokens, and a 10% chance to stop after each turn.
    """
    rng = random.Random(seed)
    fresh = iter(range(1, 1 << 60)).__next__
    blocks = lambda lo, hi: [fresh() for _ in range(rng.randint(lo, hi) // ROLLOUT_BLOCK)]
    waiting = []
    for _ in range(prompts):
        prompt = blocks(256, 1024)
        for _ in range(samples):
            turns = 1
            while turns < max_turns and rng.random() > 0.1:
                turns += 1
            waiting.append((prompt, turns))
    waiting.reverse()

    out, active, opened = [], [], 0
    recent: list[int] = []
    while waiting or active:
        while waiting and len(active) < concurrency:
            prompt, turns = waiting.pop()
            active.append([list(prompt), turns, opened])
            opened += 1
        # Any trajectory that is not generating right now may return from its tool call next.
        busy = recent[-(running - 1):] if running > 1 else []
        traj = rng.choice([t for t in active if t[2] not in busy] or active)
        recent.append(traj[2])
        full = traj[0] + blocks(128, 1024)
        out.append(Request(tuple(traj[0]), tuple(full), traj[2]))
        traj[0] = full + blocks(64, 512)
        traj[1] -= 1
        if traj[1] == 0:
            active.remove(traj)
    return out
