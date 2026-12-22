# M2 Pro benchmarks

[Back to the main result](README.md) · [Experiment index](#experiment-index) · [Reproducing](#reproducing)

## Machine and versions

| | |
|---|---|
| Chip | Apple M2 Pro, 16-core GPU, 16 GB unified memory |
| OS | macOS 27.0, build 26A5425a |
| ANECompiler | 10.26.6 |
| ANEServices | 10.19 |
| aneforge | 0.4.0 |
| MLX | 0.32.2, mlx-lm 0.31.3 |
| coremltools | 9.0 |
| Python | 3.11.15 (uv venv) |

I used [ANEForge](https://github.com/sbryngelson/ANEForge),
which compiles a tensor graph to a single ANE program and dispatches it through
the same runtime Apple's own frameworks use. The GPU side is [MLX](https://github.com/ml-explore/mlx).

## Why I split the work this way

On eight chained FP16 matrix multiplies, the tiled ANE implementation reached
12.16 TFLOPS against 4.94 for MLX on the GPU. The ANE drew about 40% as much
power under load. For a fixed amount of work, that works out to about one
sixth of the energy (716 versus 4,404 J per PFLOP). The [power log and
method](results/power.md) cover the sampling limits.

| metric | ANE | GPU (MLX) |
|---|---|---|
| peak fp16 matmul | ~12 TFLOPS (tiled) | ~5 TFLOPS |
| power under load | 8.7 W | 21.8 W |
| efficiency | 1.40 TFLOPS/W | 0.23 TFLOPS/W |
| weight streaming | ~58 GB/s | ~159 GB/s |

The ANE did more arithmetic per second here, while the GPU streamed weights
faster. That led me to try ANE prefill alongside GPU decode.

## Experiment index

Each row links to the full write-up, with the script that produced it.

| finding | where | script |
|---|---|---|
| ANE vs GPU fp16 roofline, the tiling law | [results/roofline_aneforge.md](results/roofline_aneforge.md) | `aneforge_roofline.py`, `tile2d.py` |
| Throughput tracks reduction-axis width, not weight bytes | [results/reduction_law.md](results/reduction_law.md) | `reduction_law.py` |
| One fused transformer block at 7.75 TFLOPS | [results/block_bench.md](results/block_bench.md) | `block2b.py` |
| Per-layer accuracy and W8A16 as a measured delta | [results/block_bench.md](results/block_bench.md) | `perlayer.py` |
| Power and efficiency vs the GPU | [results/power.md](results/power.md) | `power_gpu.sh`, `sustain_ane.py` |
| Attention per-op, blocking, and GPU SDPA | [results/trackc_attention.md](results/trackc_attention.md) | `trackc_perop.py`, `attn_bench.py` |
| MLX 2-bit decode roofline | [results/trackb_decode_roofline.md](results/trackb_decode_roofline.md) | `trackb_profile.py`, `trackb_gemv.py` |
| Hybrid: ANE prefill, KV bridge, GPU decode | [results/hybrid.md](results/hybrid.md) | `hybrid.py`, `contend.py` |
| Chunked prefill vs bucketed | [results/chunked_prefill.md](results/chunked_prefill.md) | `chunked.py` |
| Layer segmentation and the memory boundary | [results/segmentation.md](results/segmentation.md) | `seg_bench.py`, `full36.py` |
| The memory recipe (1 layer/program, tiling, int4) | [results/memory_reduction.md](results/memory_reduction.md) | `marginal.py`, `recipe.py` |
| Weight residency, no zero-copy with MLX | [results/residency.md](results/residency.md), [results/weight_sharing.md](results/weight_sharing.md) | `blobshare.py`, `sharetest.py` |
| int4 vs blockwise on a real 2-bit checkpoint | [results/tracka_int4_vs_blockwise.md](results/tracka_int4_vs_blockwise.md) | `tracka_cosine.py` |
| What the compiled bundle is on disk | [results/direct_backend_exp0.md](results/direct_backend_exp0.md) | `exp0_harness.py`, `exp0_manifest.py` |

## Reproducing

The scripts live at the repository root and cross-import, so they run in place.

```bash
uv venv --python 3.11 .venv
uv pip install --python .venv/bin/python -r requirements.txt
```

ANEForge compiles on first use and caches under `~/Models/.aneforge-cache`. A
failed compile can poison that cache, so check [the notes](NOTES.md) if a previously valid shape starts failing. `diskguard.py` caps the cache and
`swapgate.py` refuses to run a measurement when the machine is under swap
pressure, which badly distorts timing on a 16 GB box.

For the paired test, use an Apple Silicon machine with the dependencies above and enough space for the model and compiled weights. Check [diskguard.py](diskguard.py) first. The benchmark can evict old entries in `~/Models/.aneforge-cache` to keep the cache under 5 GB and at least 8 GB free.

```bash
log=$(mktemp)
.venv/bin/python contend.py --model Qwen/Qwen3-0.6B \
    --prompt-len 512 --bucket 512 --gen 96 \
    --duties 0 1 0 1 0 1 0 1 --out "$log"
.venv/bin/python compare_decode.py "$log"
```

Use a fresh file for each run because the benchmark appends rows. Check the first pair against the rest for warmup drift. For a different number of warmup pairs, pass `--warmup N` to the comparison script.

### Other entry points

- `aneforge_roofline.py`, `tile2d.py`, `reduction_law.py` for the GEMM rooflines
- `block2b.py`, `perlayer.py` for the transformer block
- `hybrid.py`, `contend.py`, `chunked.py` for the prefill-decode pipeline
- `trackb_profile.py`, `trackc_perop.py`, `attn_bench.py` for decode and attention
- `exp0_harness.py` for the compiled-bundle anatomy

## Upstream issues

Three issues were drafted against ANEForge 0.4.0, in [issues/](issues/). They have
version pins, minimal reproductions, and what was ruled out. They remain drafts.

- `af.sdpa` compiles then fails at dispatch with `verifyBundleAtPath: invalid model`
- A failed compile poisons the cache and the failure then reproduces from fresh processes
- The int4 LUT path wants group-wise scales to fit modern 2-bit checkpoints

## What I couldn’t measure

- One machine, 16 GB. Several late runs were taken under heavy swap, which makes
  the absolute numbers unreliable. Those write-ups say so at the top.
- The full 36-layer 8B residency and per-layer cosine runs did not complete under
  memory pressure. The trends through 12 to 18 layers were unanimous, and the
  write-ups report the partial coverage rather than extrapolating past it.
- An in-process tracing experiment to inventory the ANE submission path was not
  completed in this record.

## Lineage

This builds on open reverse-engineering of the Apple Neural Engine:
[ANEForge](https://github.com/sbryngelson/ANEForge), the
[Asahi Linux ANE driver](https://github.com/eileen-code4fun/ANE), and tinygrad's
`extra/accel/ane`. Those projects decoded the descriptor format and the dispatch
path that this study measures against.
