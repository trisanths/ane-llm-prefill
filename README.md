<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/banner-dark.png">
  <img src="docs/banner-light.png" width="100%" alt="ANE Prefill. Prompt processing on the Apple Neural Engine supplies keys and values for GPU decode.">
</picture>

# LLM prefill on the Apple Neural Engine

A prompt gives the accelerator hundreds of tokens to process in parallel. Generating the answer usually gives it one token at a time. This project implements a split inference path on Apple silicon. The Neural Engine (ANE) processes the prompt, then an MLX decoder on the GPU continues from the resulting attention cache.

The practical question is whether the ANE can start a second request while the GPU is still answering the first. On a 16 GB M2 Pro running Qwen3-0.6B in FP16, GPU decode retained **86.5% of its idle-ANE rate** under continuous prefill load. That 13.5% slowdown is the cost a scheduler would have to recover by serving more prompts.

[Reproduce the comparison](#reproduce-the-comparison) · [Execution path](#execution-path) · [Contention](#concurrent-requests) · [Kernel results](#matrix-shape-and-power) · [All experiments](BENCHMARKS.md#experiment-index)

| Engineering question | Measurement | Relevant code |
|---|---|---|
| How much does another prefill slow generation? | [Alternating idle and saturated windows](results/hybrid.md) | [Worker and timer](contend.py) |
| What does it cost to move a request between engines? | [Prompt length, compilation and KV handoff](results/hybrid.md#separate-int8-latency-experiment) | [MLX decoder](hybrid.py) |
| Which operations suit the ANE? | [Matrix geometry](results/reduction_law.md) · [Attention](results/trackc_attention.md) | [Reduction sweep](reduction_law.py) · [Block benchmark](block2b.py) |
| What limits model size on a laptop? | [Residency](results/residency.md) · [Program segmentation](results/segmentation.md) | [Memory study](marginal.py) · [Layer compilation](recipe.py) |

## Reproduce the comparison

### Analyze the saved run on any machine

Python 3 and the [committed log](results/contend.jsonl) are sufficient. Run from the repository root.

```sh
python3 compare_decode.py
```

The script pairs each idle interval with the following busy interval and rejects inconsistent settings, incomplete pairs and invalid timings. Its last line is

```text
Median retention 86.5% across 3 pairs, 38 prefills
```

Use `python3 compare_decode.py --warmup 0` to include the first pair and inspect the warmup effect.

### Collect a new run on Apple silicon

The reference machine had an M2 Pro, 16 GPU cores, 16 GB unified memory and macOS 27.0 build 26A5425a. The [software manifest](BENCHMARKS.md#machine-and-versions) records ANEForge 0.4.0, MLX 0.32.2, the compiler and runtime versions.

**Storage and cache behavior.** The model download and compiled programs require local storage. [diskguard.py](diskguard.py) can evict older entries under `~/Models/.aneforge-cache` to enforce a 5 GB cache limit and preserve 8 GB of free space. Review this behavior before running on a shared machine.

```sh
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt

log=$(mktemp)
.venv/bin/python contend.py --model Qwen/Qwen3-0.6B \
  --prompt-len 512 --bucket 512 --gen 96 \
  --duties 0 1 0 1 0 1 0 1 --out "$log"
.venv/bin/python compare_decode.py "$log"
```

Use a fresh output file because the benchmark appends rows. Record swap pressure, available disk space and whether the graph was already compiled. [Compilation notes](NOTES.md) cover failed cache entries and shape limits.

## Execution path

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/pipeline-dark.svg">
  <img src="docs/pipeline.svg" width="100%" alt="The Neural Engine prepares a prompt and hands its KV cache to MLX. A second prompt can contend with GPU decoding.">
</picture>

[ANEForge](https://github.com/sbryngelson/ANEForge) compiles the prefill graph for a fixed prompt capacity, or *bucket*. After prefill, the implementation trims padding from the keys and values (KV) of each attention layer. The [decoder](hybrid.py) adopts those tensors, applies Qwen3's per-head query and key normalization during generation, and continues on the GPU.

The contention test seeds the decoder from the **same** KV state before every window. Prompt B supplies independent work for the ANE. Both prompts use deterministic synthetic token IDs, which makes this a timing experiment. [Layer comparisons](results/block_bench.md) and a real-prompt handoff check are separate correctness tests. The current evidence does not establish token parity or a task-accuracy bound.

## Concurrent requests

The baseline is GPU generation with the ANE idle. The busy condition runs ANE prefills continuously while timing the identical generation workload. For each pair, retention equals the busy decode rate divided by its idle rate.

| Pair | Idle, tok/s | Busy, tok/s | Retained | Prefills |
|---|---:|---:|---:|---:|
| 1 · warmup | 62.57 | 65.30 | 104.4% | 13 |
| 2 | 80.42 | 70.75 | 88.0% | 12 |
| 3 | 80.15 | 69.33 | 86.5% | 13 |
| 4 | 80.69 | 69.16 | 85.7% | 13 |

The first idle interval ran about 18 tokens/s below the next three. Taking the median of the three subsequent **paired ratios** reduces sensitivity to that initial drift. All three show lower decode throughput with the ANE busy.

The worker starts 50 ms before the GPU timer and can finish one prefill after it stops. The 38 completed prefills describe the load. Dividing their token count by the GPU interval would overstate ANE throughput.

### Why the earlier estimate changed

The [initial run](results/hybrid.md#why-i-withdrew-the-998-result) showed **99.8% retention** over 48 generated tokens and 0.66 seconds. It used INT8 weights and covered only eight prefills. The revised run alternates conditions, doubles the decode length and uses FP16. Both the protocol and precision changed, so the logs cannot isolate which change explains the difference.

Qwen3-1.7B reached 16.05 GB of swap in a 17.4 GB swap space. Decode ranged from 0.42 to 37 tokens/s. Those runs cannot support a larger-model contention estimate.

## Single-request latency

A separate [INT8 experiment](results/hybrid.jsonl) used Qwen3-0.6B and a 512-token bucket. Its timings answer a different question from the FP16 concurrency test.

| Operation | Observation | Implication |
|---|---:|---|
| 512-token prompt, ANE | 110 ms | A full bucket made good use of the compiled program. |
| 512-token prompt, MLX GPU | 131 ms | The observed gap was 21 ms before accounting for deployment overhead. |
| KV handoff, 15–59 MB | 4–6 ms | Include the transfer when timing the first generated tokens. |
| First use of the 512-token bucket | 21.8 s | Compilation can dominate the first request. |
| Warm 128-token prompt in that bucket | 108 ms | Padding a short prompt still incurs the cost of the larger graph. |

A 128-token input processed at 1,186 effective tokens/s in the padded run, compared with 4,855 for the full bucket in the same sweep. Smaller buckets reduce padding but add compiled programs. [Chunked prefill](results/chunked_prefill.md) and [memory segmentation](results/memory_reduction.md) explore that tradeoff.

## Matrix shape and power

For a product of matrices of shape `M × K` and `K × N`, the reduction runs along `K`. The experiment holds `M = 1,024` and `K × N = 16,777,216` fixed. Each point therefore performs the same number of multiply-adds with the same number of weights.

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="docs/reduction-dark.svg">
  <img src="docs/reduction.svg" width="100%" alt="Median ANE throughput by reduction width. FP16 peaks at K 2048 and W8A16 at K 4096.">
</picture>

| K | N | FP16 TFLOP/s | W8A16 TFLOP/s |
|---:|---:|---:|---:|
| 1,024 | 16,384 | 5.09 | 6.55 |
| 2,048 | 8,192 | 7.64 | 8.39 |
| 4,096 | 4,096 | 5.72 | 8.54 |
| 8,192 | 2,048 | 3.26 | 4.44 |
| 16,384 | 1,024 | 1.73 | 1.75 |

At `K = 4,096`, using 8-bit weights with 16-bit activations improved throughput by about 49%. At `K = 16,384`, it made little difference. The [raw sweep](results/redlaw.jsonl) also records shapes that failed to compile. The [tiling study](results/reduction_law.md) tests how splitting the reduction changes the result.

### How much of the kernel result survives in a model?

| Workload | ANE | GPU or reference |
|---|---:|---:|
| [Eight chained FP16 linears](results/power.md), 4,096 × 4,096, M = 1,024 | 12.16 TFLOP/s | 4.94 TFLOP/s |
| Loaded median component power in that run | 8.70 W | 21.76 W |
| Energy per PFLOP in that run | 716 J | 4,404 J |
| [Fused FP16 transformer block](results/block_bench.md), 1,024 tokens | 7.75 TFLOP/s | ANE MLP alone reached 9.04 TFLOP/s |

The chained linears favor the ANE. In the [isolated attention comparison](results/trackc_attention.md), GPU flash attention was about 2.4× faster. Moving that operation requires accounting for where the KV cache lives. Component power readings alone cannot establish battery life or energy per completed answer.

## GPU decode and speculative verification

The [Metal benchmarks](metal_decode/RESULTS.md) isolate GPU generation from ANE contention. On Qwen3-1.7B with 4-bit weights, the standard MLX-LM stream produced 131.6 tokens/s. A loop that waited for each token before submitting the next produced 55.8 tokens/s. This is why comparisons against a blocking loop can overstate an optimization.

A separate [speculative decoding test](metal_decode/spec_bench.py) paired a 4-bit Qwen3-8B target with a 4-bit Qwen3-0.6B draft. The [custom Metal kernel](metal_decode/qmv_h2.py) reuses a weight read across several proposed tokens. The target verified each group in one forward pass.

| Prompt | Best stock speculation | Best custom verification | Draft length at custom best |
|---|---:|---:|---:|
| Code | 0.94× | 1.35× | 3 |
| Prose | 0.61× | 0.81× | 3 |
| Explanation | 0.69× | 0.85× | 2 |
| List | 0.75× | 0.95× | 2 |

Each ratio uses the target alone as 1.00×. The best per-prompt settings above vary. With the draft length fixed at two, mean speed was 0.75× for stock speculation and 0.97× for custom verification. Only the code example cleared the baseline. These four prompts used greedy decoding and 192 generated tokens each. [Verification cost and method](metal_decode/RESULTS.md#speculative-decoding-2026-11-11-evening)

## Next experiments

1. **Validate the handoff.** Compare logits and greedy outputs against an MLX-only reference on the same prompts, weights and precision. Report exact matches and downstream accuracy separately.
2. **Test a scheduler.** Replay the same arrival trace through GPU-only and split execution. Compare completed requests per second at a fixed p95 time-to-first-token and inter-token latency budget.
3. **Test the memory boundary.** Repeat the larger-model trial with per-layer compilation, recording peak resident memory, compilation time and swap. Exclude windows where memory pressure dominates timing.

[Experiment index and reproduction commands](BENCHMARKS.md) · [Kernel measurements](results/) · [Benchmark implementation](contend.py) · [Comparison script](compare_decode.py)
