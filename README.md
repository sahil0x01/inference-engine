# Qwen3 inference engine

A single-request engine for Qwen3-0.6B. [engine.py](engine.py) uses the Hugging Face model for the forward pass and implements greedy decoding in PyTorch. The baseline passes the full sequence to the model at each step with KV caching disabled.

## CPU benchmark history

MacBook Air M2, 16 GB unified memory, CPU, FP32, batch size 1. Each row reports the mean of five measured requests after two warmups.

| Version | Implementation | TTFT (ms) ↓ | TPOT (ms) ↓ | E2E (ms) ↓ | Output tokens/s ↑ | Speedup |
|---|---|---:|---:|---:|---:|---:|
| v0.1 | Full sequence, no KV cache | 156.41 | 155.04 | 4652.43 | 6.45 | 1.00× |

The prompt `The capital of France is` contains 5 tokens. All five runs generated 30 tokens. The first token took 156 ms on average. The remaining 29 took about 4.50 seconds combined, or 96.6% of generation time.

<details>
<summary>v0.1 measured runs</summary>

| Run | TTFT (ms) | TPOT (ms) | E2E (ms) | Output tokens/s |
|---|---:|---:|---:|---:|
| 1 | 156.17 | 156.39 | 4691.34 | 6.39 |
| 2 | 155.24 | 154.48 | 4635.05 | 6.47 |
| 3 | 157.97 | 155.49 | 4667.22 | 6.43 |
| 4 | 156.47 | 154.59 | 4639.62 | 6.47 |
| 5 | 156.21 | 154.23 | 4628.92 | 6.48 |

</details>

## Reproduce the baseline

Run from this directory. The first model load downloads the pretrained weights.

```bash
uv venv --python 3.11
source .venv/bin/activate
uv pip install torch==2.15.0 transformers==4.57.6
python3 engine.py
python3 benchmark.py
```

[benchmark.py](benchmark.py) starts the clock immediately before generation and timestamps each selected token. Timing excludes model loading, input tokenization and conversion of output IDs to text.

- **TTFT** measures time until the first output token is available.
- **TPOT** averages the gaps between consecutive output tokens, using (E2E − TTFT) / 29 for these runs.
- **E2E** measures generation time through the last token.
- **Output tokens/s** averages each request’s generated token count divided by its E2E time in seconds.

For each improvement, verify the generated IDs, repeat the workload and commit the code and new results together. Compute speedup from mean tokens/s relative to v0.1 on the same hardware. Record Modal GPU benchmarks separately with their own baseline.

## Correctness checks

With the environment above active, run the following from the project root.

```bash
uv pip install pytest
python3 -m pytest test_correctness.py -v
```

The suite compares greedy token IDs against Hugging Face on five prompts, checks zero and one-token limits, and forces EOS to verify early stopping. Both paths currently share the same model forward pass, so these tests cover the generation loop. The reference uses `use_model_defaults=False` to keep Qwen's sampling defaults from overriding greedy decoding.
