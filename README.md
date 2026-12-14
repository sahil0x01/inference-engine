# Qwen3 inference engine

PyTorch implementation of Qwen3-0.6B following [Eason Huang’s article](https://easonhuang.dev/blog/llm_inference_engine).

## Run

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch==2.15.0 transformers==4.57.6 pytest modal
python engine.py
python -m pytest -q
python benchmark.py
```

For Modal, authenticate once with `modal setup`. The GPU runs are billable.

```bash
modal run modal_runner.py --action download
modal run modal_runner.py --action benchmark
modal run modal_runner.py --action context
```

## Benchmarks

Batch size 1, greedy decoding, no KV cache. Five runs after two warmups. Latencies in ms.

| 5 input → 30 output | Device | TTFT | TPOT | E2E | Tokens/s |
|---|---|---:|---:|---:|---:|
| v0.1 Transformers | M2 CPU FP32 | 156.41 | 155.04 | 4652.43 | 6.45 |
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
