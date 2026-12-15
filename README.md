# Qwen3 inference engine

PyTorch inference engine for Qwen3-0.6B.

## Run

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch==2.15.0 transformers==4.57.6 pytest modal
python engine.py
python engine.py --static --cache
python -m pytest -q
python benchmark.py
```

For Modal, authenticate once with `modal setup`. The GPU runs are billable.

```bash
modal run modal_runner.py --action download
modal run modal_runner.py --action benchmark
modal run modal_runner.py --action context
modal run modal_runner.py --action static
modal run modal_runner.py --action cache
modal run modal_runner.py --action continuous
modal run modal_runner.py --action chunked
modal run modal_runner.py --action ragged
modal run modal_runner.py --action paged
modal run modal_runner.py --action prefix
modal run modal_runner.py --action graphs
modal run modal_runner.py --action overlap
modal run modal_runner.py --action compile
```

## Benchmarks

Greedy decoding. KV caching is opt-in via `--cache` for either CPU demo. Batch size 1 unless specified. Five runs after two warmups. Latencies in ms.

| 5 input → 30 output | Device | TTFT | TPOT | E2E | Tokens/s |
|---|---|---:|---:|---:|---:|
| v0.2 Custom Qwen3 | M2 CPU FP32 | 137.49 | 140.08 | 4199.92 | 7.15 |
| Stage 00 Custom Qwen3 | L4 BF16 | 37.62 | 37.37 | 1121.33 | 26.75 |

### L4 context length

Synthetic prompts, seed 42, fixed output length. Peak memory is PyTorch allocation.

| Input | Output | TTFT | TPOT | E2E | Tokens/s | ITL p99 | Peak GiB |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 5 | 30 | 37.43 | 37.73 | 1131.57 | 26.51 | 45.36 | 1.119 |
| 128 | 128 | 39.95 | 38.37 | 4912.96 | 26.07 | 46.50 | 1.123 |
| 512 | 128 | 39.15 | 38.64 | 4946.37 | 25.88 | 48.75 | 1.132 |
| 1024 | 128 | 39.84 | 41.56 | 5317.73 | 24.07 | 43.71 | 1.142 |

### Stage 01 · Static batching on L4 BF16

5 synthetic input tokens → 30 outputs per request, seed 42. Speedup uses batch 1 from this sweep. Timing includes batch construction and excludes queue wait.

| Batch | TTFT | E2E | Total tok/s | Tok/s per request | Speedup | Peak GiB |
|---:|---:|---:|---:|---:|---:|---:|
| 1 | 41.52 | 1230.21 | 24.39 | 24.39 | 1.00× | 1.119 |
| 2 | 38.08 | 1127.29 | 53.22 | 26.61 | 2.18× | 1.119 |
| 4 | 40.47 | 1223.20 | 98.10 | 24.53 | 4.02× | 1.121 |
| 8 | 40.21 | 1199.17 | 200.14 | 25.02 | 8.21× | 1.123 |
| 16 | 43.72 | 1375.01 | 349.09 | 21.82 | 14.32× | 1.129 |
| 32 | 39.14 | 1181.71 | 812.38 | 25.39 | 33.31× | 1.139 |

### Stage 02 · KV cache on L4 BF16

Paired static batches, seed 42. Each pair shows off → on. Cached decode uses native grouped-query attention for equal lengths.

| Batch | Input → output | Total tok/s | Speedup | TPOT (ms) | Peak GiB |
|---:|---:|---:|---:|---:|---:|
| 1 | 5 → 30 | 23.21 → 24.36 | 1.05× | 43.06 → 40.98 | 1.119 → 1.122 |
| 8 | 5 → 30 | 183.48 → 189.82 | 1.03× | 43.59 → 41.98 | 1.125 → 1.150 |
| 32 | 5 → 30 | 714.25 → 744.90 | 1.04× | 44.71 → 42.91 | 1.141 → 1.245 |
| 1 | 512 → 128 | 23.80 → 24.84 | 1.04× | 42.01 → 40.24 | 1.133 → 1.197 |
| 8 | 512 → 128 | 42.17 → 179.64 | 4.26× | 189.90 → 43.63 | 1.248 → 1.767 |
| 1 | 1024 → 128 | 22.24 → 23.99 | 1.08× | 44.96 → 41.67 | 1.143 → 1.263 |

### Stage 03 · Continuous batching on L4 BF16

Four slots, 16 staggered requests, 32–128 input tokens and 4–32 output tokens. Both use KV caching. Three measured runs after one warmup per scheduler. Latencies include queue wait for TTFT and E2E.

| Scheduler | Total tok/s | TTFT p50 (ms) | E2E p50 (ms) | ITL p99 (ms) | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Static | 42.77 | 2320.59 | 3008.48 | 50.64 | 1.197 |
| Continuous | 68.64 | 878.90 | 1732.96 | 91.69 | 1.192 |

### Stage 04 · Chunked prefill on L4 BF16

Four slots, 16 staggered requests, 256–1024 input tokens, 4–32 output tokens. Three runs after one warmup per mode. The budget counts real input tokens per tick. Both modes run separate decode and prefill passes.

| Prefill | Total tok/s | TTFT p50 (ms) | E2E p50 (ms) | ITL p99 (ms) | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Full prompt | 69.56 | 914.28 | 1721.28 | 90.87 | 1.616 |
| Chunked, budget 256 | 46.07 | 1873.27 | 2931.77 | 91.58 | 1.601 |

### Stage 05 · Ragged FlashAttention on L4 BF16

Same Stage 04 workload and 256-token budget. Three runs after one warmup. The packed path runs decode and prefill together.

| Attention path | Total tok/s | TTFT p50 (ms) | E2E p50 (ms) | ITL p99 (ms) | Peak GiB |
|---|---:|---:|---:|---:|---:|
| Dense chunked | 46.20 | 1882.86 | 2930.46 | 94.90 | 1.601 |
| Ragged FlashAttention | 63.18 | 1088.31 | 1817.11 | 55.19 | 1.579 |

### Stage 06 · Paged KV cache on L4 BF16

Same Stage 05 workload and 256-token budget. Three runs after one warmup. FlashInfer may compile on first use.

| KV layout | KV token capacity | Total tok/s | TTFT p50 (ms) | E2E p50 (ms) | ITL p99 (ms) | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|
| Fixed slots, PyTorch FlashAttention | 4220 | 61.04 | 1157.85 | 1919.21 | 53.77 | 1.579 |
| 224 × 16-token pages, FlashInfer | 3584 | 63.19 | 1194.68 | 1692.25 | 52.67 | 1.576 |

The paged runs had zero preemptions. Peak allocation includes the attention workspace.

### Stage 07 · Prefix caching on L4 BF16

16 queued requests, eight slots, 768 shared prompt tokens plus 48 unique tokens, and 24 output tokens per request. Same KV pool and 512-token step budget in every mode. Mean of three trials. Warm priming is outside the timer.

| Prefix cache | Prompt token hits | Total tok/s | TTFT p50 (ms) | Peak GiB |
|---|---:|---:|---:|---:|
| Off | 0.00% | 139.06 | 915.50 | 2.073 |
| Cold | 47.06% | 145.92 | 874.35 | 2.073 |
| Warm | 94.12% | 184.46 | 562.26 | 2.071 |

### Stage 08 · CUDA graphs on L4 BF16

16 requests, eight slots, warm prefixes. Decode-heavy uses 48 outputs per request in a backlog. Staggered uses 24 outputs and 200 ms between arrivals. Mean of three trials. Graph setup took 741 ms after kernel compilation and is excluded from timing.

| Workload | Decode path | Total tok/s | TPOT p50 (ms) | ITL p99 (ms) | Peak GiB |
|---|---|---:|---:|---:|---:|
| Decode-heavy | Paged eager | 179.22 | 44.65 | 48.39 | 2.066 |
| Decode-heavy | Bucketed eager | 172.48 | 46.44 | 53.11 | 2.097 |
| Decode-heavy | CUDA graph | 806.81 | 9.18 | 9.41 | 2.102 |
| Staggered | Paged eager | 93.85 | 44.71 | 46.53 | 2.066 |
| Staggered | Bucketed eager | 95.03 | 43.65 | 45.24 | 2.097 |
| Staggered | CUDA graph | 118.76 | 9.54 | 44.62 | 2.100 |

### Stage 09 · Overlap scheduling on L4 BF16

16 staggered requests, 512 warm prefix tokens, 48 output tokens per request. Both paths use CUDA graphs. Three measured trials after one warmup per rate.

| Requests/s | Scheduler | Total tok/s | TTFT p50 (ms) | TPOT p50 (ms) | ITL p99 (ms) | Peak GiB |
|---:|---|---:|---:|---:|---:|---:|
| 1.8 | Serial | 87.69 | 46.05 | 8.06 | 8.45 | 2.099 |
| 1.8 | Overlap | 87.88 | 46.51 | 7.66 | 7.81 | 2.143 |
| 8 | Serial | 330.21 | 49.76 | 11.80 | 45.34 | 2.101 |
| 8 | Overlap | 331.66 | 49.25 | 10.60 | 51.57 | 2.145 |

At 8 requests/s, overlap ITL p99 was 44.47, 43.75, and 66.50 ms across the three trials.

### Stage 10 · torch.compile and tuning on L4 BF16

All runs use overlap scheduling, prefix caching, and CUDA graphs. Two measured trials per setting after warmup. Timed trials start with an empty prefix index.

**Backlog** — 72 requests queued together, 519 input tokens on average, and 64 output tokens each.

| Mode | Token budget | KV pages | Slots / largest graph | Total tok/s | TTFT p50 (ms) | TPOT p50 (ms) | ITL p99 (ms) | Preemptions | Peak GiB |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Eager | 512 | 2048 | 64 | 1076.39 | 1627.41 | 32.73 | 80.53 | 2 | 4.902 |
| Compile | 512 | 2048 | 64 | 1401.59 | 1181.07 | 25.45 | 58.33 | 2 | 4.902 |
| Compile | 1024 | 2048 | 64 | 1524.79 | 682.99 | 28.30 | 45.32 | 3 | 4.909 |
| Compile | 2048 | 2048 | 64 | 1504.26 | 623.71 | 29.50 | 73.14 | 4 | 4.938 |
| Compile, expanded | 2048 | 4096 | 128 | 1725.66 | 609.17 | 31.09 | 71.26 | 0 | 8.527 |

**Low load** — 12 requests arrive at 1.8 requests/s.

| Mode | Total tok/s | TTFT p50 (ms) | TPOT p50 (ms) | ITL p99 (ms) |
|---|---:|---:|---:|---:|
| Eager | 115.75 | 47.17 | 7.69 | 21.72 |
| Compile, budget 512 | 117.57 | 32.84 | 6.20 | 6.57 |
| Compile, expanded | 117.57 | 32.62 | 6.20 | 6.61 |

### Same-GPU comparison

```bash
modal run final_benchmark_modal.py --output final-l4-results.json
```

The runner uses one L4 and runs this engine, vLLM 0.34.0, and SGLang 0.5.23 sequentially. Each uses the same BF16 checkpoint, greedy decoding, and the EOS IDs from Qwen3’s generation config. The benchmark sends token IDs through each engine’s native API.

Each timed case has 100 requests. The random-prompt workload runs as a backlog and with Poisson arrivals at 1, 1.8, 2, 4, 8, and 16 requests/s. The shared-prefix case uses 384 common tokens and runs at 8 requests/s. Our engine uses 4,096 KV pages of 16 tokens. vLLM and SGLang use their own KV capacity defaults. The JSON report includes output token counts, throughput, and p50/p90/p99 for TTFT, TPOT, ITL, and end-to-end latency.

All 24 cases shown here completed in the same L4 session. Each case has one timed trial after warmup. Latencies are in milliseconds.

The completed benchmark run on December 15, 2026 incurred **$0.97 USD** in metered Modal usage before credits. The total includes the smoke tests and warmup, with $0.521 for the L4, $0.266 for CPU, $0.180 for memory, and less than $0.001 for network egress. [Modal run](https://modal.com/apps/sahil0x01/main/ap-EzoY2afSXCqVEwU5fF8IBU)

| Engine | Backlog tok/s | TTFT p50 at 1.8 req/s | TPOT p99 at 16 req/s | Shared-prefix ITL p99 at 8 req/s |
|---|---:|---:|---:|---:|
| Ours | 1742.13 | 32.59 | 16.03 | 29.75 |
| vLLM 0.34.0 | 1722.48 | 45.08 | 34.64 | 24.88 |
| SGLang 0.5.23 | 1582.63 | 24.80 | 24.55 | 24.14 |

Our backlog throughput was 1.1% above vLLM in this trial. Our p99 time per output token at 16 requests/s was 16.03 ms, the lowest of the three. SGLang led on median time to first token at 1.8 requests/s and on p99 inter-token latency in the shared-prefix case. [Full results](final-l4-results.json)
