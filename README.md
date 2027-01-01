# prefix-cache-replay

Replay LLM request traces through the **real prefix-cache code of SGLang and vLLM**, on a
laptop CPU. No GPU, no model weights.

An engine decides which KV blocks to keep or evict in ordinary Python (vLLM) or Rust
(SGLang) on the host. This project imports those classes from the released packages, feeds
them production request traces, and compares the result with the best any policy could do.

Engines: SGLang 1.0.1 and vLLM 0.36.0.

## Findings

**1. At the same capacity, SGLang and vLLM cache almost equally well, and both are far from
optimal at realistic sizes.** The largest gap between the two LRU implementations over 21
configurations is 0.84 percentage points. With 2.1M tokens of cache on the Mooncake
conversation trace, both serve about 9% of prompt tokens from cache, where the offline
optimum is 32%. LFU and SLRU are worse than LRU at 2M tokens and above on both production
traces, and slightly better (at most 0.6 points) below that.

![Hit ratio against capacity](results/traces.png)

**2. Two details of SGLang's tree explain that small gap.** vLLM is never behind. SGLang
catches up once both of these are changed (remaining difference: at most 0.03 points):

- *Eviction removes a whole leaf*, even when fewer blocks are needed. Trimming only the tail
  of the leaf gains 0.09 points on average, 0.74 at most.
- *A partial match refreshes the part that did not match.* When a lookup ends inside a node,
  the unmatched tail is also marked as just used. Leaving its age alone gains 0.09 points on
  average, 0.33 at most.

Both are small. Anyone hoping for a large win from finer eviction will not find it in these
traces.

**3. In multi-turn RL rollouts, how many trajectories are open matters more than how blocks
are evicted.** With 0.26M tokens of cache, LRU serves 95% of prompt tokens with 32 open
trajectories and 44% with 256. Even the *optimal* policy reaches only 76% with 256 open,
below plain LRU with 32. In every configuration where open trajectories × mean context stays
below 0.7 of the capacity, LRU is within 0.4 points of optimal.

![RL rollout](results/rollout.png)

In [slime](https://github.com/THUDM/slime) this is controlled by `--sglang-server-concurrency`
(default 512 per engine), because slime holds that semaphore for a whole trajectory. The
effect itself is known: [CONCUR](https://arxiv.org/abs/2601.22705) and
[ThunderAgent](https://arxiv.org/abs/2602.13692) build schedulers around it. What is added
here is a way to see it on a CPU, with the engine's own cache code and an upper bound.

## What is real and what is simulated

| Part | Status |
|---|---|
| vLLM `BlockPool` | Real code from the released package |
| SGLang `UnifiedRadixCache` (default, Rust core) and its block allocator | Real code from the released package |
| The two SGLang variants | My changes, on SGLang's older pure-Python `RadixCache`. That tree gives exactly the same LRU hit ratio as the default one in all 21 trace configurations |
| `conversation` and `toolagent` requests | Real production traces published by [Mooncake](https://github.com/kvcache-ai/Mooncake) |
| `synthetic` trace | Published by Mooncake as synthetic |
| RL rollout requests | **Synthetic.** Batch shape follows slime's example scripts; all lengths are assumptions, listed in `workloads.py` |
| Scheduler, batching, timing, GPU | **Not modelled.** Requests are replayed in order |

So these are hit ratios, not latency or throughput. Lowering concurrency can also leave a GPU
idle, and this project cannot show where that trade-off turns.

More limits:

- The Mooncake traces identify prompts in blocks of 512 tokens and do not include the
  generated text, so sharing inside a block and reuse of outputs are invisible.
- A whole cluster's trace is replayed into one cache. Capacities are not per-GPU figures.
- Holding memory for 8 or 32 requests at once, instead of 1, changes the trace results by
  less than 0.1 points. Rollouts use 8.
- SGLang's `tlru` policy targets tail latency rather than hit ratio and is not included.

## Run it

Python 3.13 on Linux x86-64. The engines are installed without their GPU dependencies, and the
extra index gives the much smaller CPU build of PyTorch.

```bash
pip install --no-deps -r engines.txt
pip install -r requirements.txt --extra-index-url https://download.pytorch.org/whl/cpu
pip install --no-deps -e .

pytest                          # about 20 seconds
python scripts/run.py traces    # downloads the traces on first use
python scripts/run.py rollout
python scripts/run.py running
python scripts/plot.py          # figures and full tables
```

All three experiments together take about 3 minutes on 4 cores. Raw results are in
`results/*.jsonl`.

## How it is checked

- With unlimited memory, every cache must reach the hit ratio computed directly from the
  definition.
- The offline optimum equals exhaustive search on small cases, and no cache ever beats it.
- SGLang's two trees must agree exactly under LRU, LFU and SLRU.
- No run may exceed its capacity, lose a block or leave one locked.

## Related work

- [When Fancy Eviction Fails](https://arxiv.org/abs/2609.28870) compares 14 policies and the
  offline optimum on larger traces with its own simulator, and also finds LRU hard to beat.
- [KVCache Cache in the Wild](https://arxiv.org/abs/2506.02634) characterises production
  workloads and proposes workload-aware eviction.
- [Penelope](https://arxiv.org/abs/2611.00391) evicts from the start of private histories in
  SGLang.
- [WAR](https://arxiv.org/abs/2607.17299) schedules agentic RL rollouts by cache state.

## Next

- Measure the concurrency trade-off on a real GPU with slime or verl.
- Replace the assumed rollout lengths with recorded ones.
- Propose the two tree changes to SGLang, on the Rust core.

Built with the help of Claude Code. MIT license.
