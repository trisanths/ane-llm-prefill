# ANE prefill alongside GPU decode on an M2 Pro

On Qwen3-0.6B the GPU retained **86.5%** of its decode rate while the ANE
continuously prefilled other requests. I alternated idle and saturated ANE
windows, then divided each saturated decode rate by its paired idle rate.
The median excludes the first pair, which was still warming up.

| Pair | ANE idle (tokens/s) | ANE saturated (tokens/s) | Retained | Prefills |
|---|---:|---:|---:|---:|
| 1 (warmup) | 62.57 | 65.30 | 104.4% | 13 |
| 2 | 80.42 | 70.75 | 88.0% | 12 |
| 3 | 80.15 | 69.33 | 86.5% | 13 |
| 4 | 80.69 | 69.16 | 85.7% | 13 |

Each window covered 96 decode tokens.

The worker reported 38 prefills of 512 tokens each across the last three saturated runs. It starts 50 ms before the decode timer and can finish one last prefill after the timer stops. That makes the count useful for describing the load. Dividing it by the GPU timer would overestimate the ANE rate. The run includes 51 prefills
if you count warmup. These measurements describe a continuously busy
ANE. They don't estimate latency under a particular request arrival rate.

[Recalculate the table](../compare_decode.py) · [Last eight rows of the FP16 run](contend.jsonl) · [Benchmark](../contend.py)

## Why I withdrew the 99.8% result

The first test used int8 weights and decoded just 48 tokens in 0.66 s.
The rates were 72.58 tokens/s alone and 72.45 with ANE prefill. That short
window covered only eight prefills. In longer tests, Metal compilation and
warmup also distorted baselines taken at the start. Alternating conditions
made the drift visible. The FP16 run above changed both the protocol and
precision, so I can't attribute the difference to one change.

For Qwen3-1.7B, swap reached 16.05 GB of 17.4 GB and decode varied from
0.42 to 37 tokens/s. I couldn't measure contention reliably at that size.
See the [memory measurements](segmentation.md).

## Separate int8 latency experiment

Qwen3-0.6B, int8 weights on both engines, 512-token bucket. The following
tables come from the earlier latency experiment.
[Rows](hybrid.jsonl) · [Code](../hybrid.py) · [Second pass](../hybrid2.py)

## Time to first token

| | ANE prefill | GPU prefill (MLX) |
|---|---|---|
| 512-token prompt | 0.110 s | 0.131 s |
| tokens/s | 4649 | 3913 |

The GPU took 1.19× as long on a prompt that filled its bucket. The gap was smaller than on chained matrix multiplies. Qwen3-0.6B has a
hidden size of 1024, so every reduction is already narrow and the reduction-width
advantage from item 3 has little to bite on. And the ANE always pays for the full
512-token bucket even when the real prompt is shorter, while MLX prefills only
the real length.

The bucket effect is visible directly. A 128-token prompt padded into the 512
bucket gets 1186 tokens/s of effective prefill, against 4855 tokens/s for a
512-token prompt that fills its bucket. Bucket granularity is the single biggest
lever on TTFT for short prompts.

## Cold versus cached

| | 128-token prompt | 512-token prompt |
|---|---|---|
| cold, first use of the bucket | 21.8 s | 0.127 s |
| warm | 0.108 s | 0.105 s |

The 21.8 s is the one-time compile of the 512-token prefill program. The second
row is cheap because the bucket was already compiled by the first. This is the
"compile once per machine" property from step 1, and it is why bucketing is
mandatory rather than an optimization: every distinct prompt length would
otherwise pay 20 seconds.

## KV handoff costs 4 to 6 ms

Adopting the ANE's per-layer K and V into MLX costs 4 to 6 ms for 15 to 59 MB of
cache. That is consistent with the 50 GB/s host copy rate measured in item 2, and
it confirms the prediction from item 1b that the bridge would not be
transfer-bound. `LlamaPrefill._prefill_seed` returns K and V already trimmed to
the real positions, and MLX adopts them directly.

## Why 0.6B and not 4B

In the original int8 run, the batched prefill program failed to compile at
1.7B. The later contention test at 1.7B ran into swap pressure.

The failure reports as `ane_e5rt_program_compile failed (mask=0x4)`, which looks
like a compiler limit. Underneath, one attempt surfaced the real error:
`[Errno 28] No space left on device`. Each prompt-length bucket is a separate
compiled program holding the full model's baked weights, so a handful of
attempts at 1.7B consumed 9.5 GB of compile cache and filled a volume that
started at 97 percent. The failures then persisted through the cache-poisoning
mechanism from step 2b, where a failed compile leaves an entry that identical
graphs hit forever after.

After clearing the cache, with 21 GB free, 1.7B still failed at the same graph
hash, and the attempt itself consumed 7 GB. So there are two compounding limits,
disk headroom and something in the multi-output prefill program at that size, and
this machine cannot separate them cleanly.

Qwen3-0.6B compiles and runs reliably in both fp16 and int8, so the architecture
is validated end to end at that size. Moving to 4B needs roughly 8 GB for the
download plus 4 GB per int8 bucket program, which does not fit beside the 17 GB
of existing Hugging Face cache on this volume.

## Correctness

The decoder is a Qwen3 implementation in MLX driven by the same weights the ANE
uses, including per-head q and k RMSNorm, which Qwen3 has and Llama does not. It
produces coherent continuations from a real prompt and gibberish from random
token IDs, which is the expected behavior for both. Per-layer cosine for the
prefill path is covered in the [block measurements](block_bench.md). The handoff test doesn’t establish token-by-token agreement or a task accuracy bound.
