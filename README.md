![Apple Neural Engine — LLM prefill on an M2 Pro](docs/cover.svg)

I wanted to know what would happen if I gave my MacBook a second prompt while it was still answering the first one. Could the Neural Engine process the new prompt without slowing down the GPU?

On my 16 GB M2 Pro, **GPU decode slowed by 13.5%** when I kept the Neural Engine busy. I originally thought the two could run together almost for free. My first benchmark lasted less than a second.

[Paired measurements](results/hybrid.md) · [All benchmarks](BENCHMARKS.md#experiment-index) · [Run on a Mac](BENCHMARKS.md#reproducing) · [Lab notes](NOTES.md)

## What changed between runs

I used Qwen3-0.6B in FP16. The GPU generated 96 tokens at a time. I alternated between leaving the Neural Engine idle and having it process 512-token prompts continuously.

| Run | GPU alone | GPU with ANE busy | Decode rate retained |
|---|---:|---:|---:|
| Warmup | 62.57 tok/s | 65.30 tok/s | 104.4% |
| 1 | 80.42 tok/s | 70.75 tok/s | 88.0% |
| 2 | 80.15 tok/s | 69.33 tok/s | 86.5% |
| 3 | 80.69 tok/s | 69.16 tok/s | 85.7% |

The first row is why I paired the runs. The GPU got faster as it warmed up, enough to make the second run look like a win. The median of the three remaining ratios is **86.5%**. The ANE worker processed 38 prompts across those three runs.

The [original test](results/hybrid.md#why-i-withdrew-the-998-result) used int8 weights and a shorter window. Both changed in the rerun. I also tried the 1.7B model, but the machine was swapping too heavily to get a useful comparison.

## Check the numbers

From the repository root, Python 3 is enough. This reads the [saved log](results/contend.jsonl) without loading weights or compiling anything.

```sh
python3 compare_decode.py
```

[The benchmark](contend.py) launches the worker slightly before timing decode and lets the last prefill finish. The table measures contention. To estimate whether a server could serve more people this way, I'd need a queue of requests and a latency target.

## Where the time goes

- [Matrix shape](results/reduction_law.md) — I held the weight size and FLOP count fixed. Changing the dimensions alone moved FP16 throughput from 1.73 to 7.64 TFLOPS.
- [Power](results/power.md) — On eight chained matrix multiplies, I measured 8.70 W on the ANE and 21.76 W on the GPU. The ANE also finished the arithmetic faster. Those are component readings for this kernel.
- [Attention](results/trackc_attention.md) — The GPU was faster at attention in the configurations I tested. That makes the location of the KV cache matter.
- [Memory](results/memory_reduction.md) — Compiling a layer at a time changed how much memory I could use for weights.

The [benchmark guide](BENCHMARKS.md) links the scripts, hardware versions, failed runs and reproduction commands.
