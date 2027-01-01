"""Draw the two figures and print the tables used in the README."""
from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from statistics import mean

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

from prefix_replay.workloads import rollout

INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
BLUE = "#257de0"
RESULTS = Path("results")

plt.rcParams.update({
    "font.size": 10, "text.color": INK, "axes.labelcolor": MUTED, "axes.edgecolor": GRID,
    "xtick.color": MUTED, "ytick.color": MUTED, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "axes.axisbelow": True,
})


def load(name: str) -> list[dict]:
    return [json.loads(line) for line in (RESULTS / f"{name}.jsonl").open()]


def traces() -> None:
    hit = {(r["workload"], r["capacity"], r["system"]): 100 * r["hit_ratio"]
           for r in load("traces")}
    caps = sorted({k[1] for k in hit})
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for ax, w in zip(axes, ("conversation", "toolagent")):
        x = [c * 512 / 1e6 for c in caps]
        for system, label, color, style in (
                ("belady", "Offline optimum", INK, "--"), ("sglang-lru", "SGLang LRU", BLUE, "-"),
                ("sglang-lfu", "SGLang LFU", MUTED, "-")):
            ax.plot(x, [hit[w, c, system] for c in caps], color=color, ls=style, lw=2, label=label)
        ax.scatter(x, [hit[w, c, "vllm"] for c in caps], s=42, facecolor="white", edgecolor=BLUE,
                   lw=1.6, zorder=3, label="vLLM")
        ax.set_xscale("log", base=2)
        ax.set_xticks(x, [f"{v:.2g}" for v in x])
        ax.set_ylim(0, 65)
        ax.set_title(f"Mooncake {w} trace", loc="left", color=INK)
        ax.set_xlabel("Cache capacity (million tokens)")
    axes[0].set_ylabel("Prompt tokens served from cache (%)")
    axes[0].legend(frameon=False, loc="upper left", labelcolor=INK)
    fig.savefig(RESULTS / "traces.png", dpi=170)

    print("max |default tree - python tree|:",
          max(abs(hit[w, c, "sglang-lru"] - v) for (w, c, s), v in hit.items() if s == "py-"))
    for a, b in (("py-partial", "py-"), ("py-stale", "py-"), ("py-both", "py-"),
                 ("vllm", "sglang-lru"), ("vllm", "py-both")):
        d = [v - hit[w, c, b] for (w, c, s), v in hit.items() if s == a]
        print(f"{a} minus {b or 'py'}: min {min(d):.2f} mean {mean(d):.2f} max {max(d):.2f}")
    for w in ("conversation", "toolagent", "synthetic"):
        print(f"\n{w}\n| Capacity (tokens) | vLLM | SGLang LRU | SGLang LFU | SGLang SLRU "
              "| Optimum |\n|---|---|---|---|---|---|")
        for c in caps:
            row = [hit[w, c, s] for s in
                   ("vllm", "sglang-lru", "sglang-lfu", "sglang-slru", "belady")]
            print(f"| {c * 512 / 1e6:.2f}M | " + " | ".join(f"{v:.1f}" for v in row) + " |")


def rollouts() -> None:
    hit = defaultdict(list)
    for r in load("rollout"):
        hit[r["capacity"], r["concurrency"], r["system"]].append(100 * r["hit_ratio"])
    caps, conc = (sorted({k[i] for k in hit}) for i in (0, 1))
    context = mean(len(r.full) for s in range(5) for r in rollout(256, seed=s))
    print(f"\nmean context per request: {context * 64:.0f} tokens")
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.6), sharey=True, layout="constrained")
    for c, color, mark in zip(caps, (BLUE, MUTED, INK), "osD"):
        y = [mean(hit[c, n, "sglang-lru"]) for n in conc]
        name = f"{c * 64 / 1e6:.2g}M tokens"
        axes[0].plot(conc, y, color=color, marker=mark, lw=2, ms=6, label=name)
        axes[1].plot([n * context / c for n in conc], y, color=color, marker=mark, ls="none", ms=7)
    for ax in axes:
        ax.set_xscale("log", base=2)
        ax.set_ylim(0, 100)
    axes[0].set_xticks(conc, conc)
    axes[0].set_xlabel("Open trajectories")
    axes[0].set_ylabel("Prompt tokens served from cache (%)")
    axes[0].set_title("SGLang LRU, synthetic RL rollout", loc="left", color=INK)
    axes[0].legend(title="Cache capacity", frameon=False, loc="lower left", labelcolor=INK)
    axes[1].axvline(1, color=MUTED, lw=1, ls="--")
    ticks = [1 / 16, 1 / 8, 1 / 4, 1 / 2, 1, 2, 4, 8, 16]
    axes[1].set_xticks(ticks, [f"{t:g}" for t in ticks])
    axes[1].set_xlabel("Open trajectories × mean context ÷ capacity")
    axes[1].set_title("Same points against memory demand", loc="left", color=INK)
    fig.savefig(RESULTS / "rollout.png", dpi=170)
    print("| Capacity | Open | vLLM | SGLang LRU | Optimum | demand |\n|---|---|---|---|---|---|")
    for c in caps:
        for n in conc:
            print(f"| {c * 64 / 1e6:.2f}M | {n} | " + " | ".join(
                f"{mean(hit[c, n, s]):.1f}" for s in ("vllm", "sglang-lru", "belady"))
                + f" | {n * context / c:.2f} |")
    print("largest seed-to-seed range:", max(max(v) - min(v) for v in hit.values()))


if __name__ == "__main__":
    traces()
    rollouts()
