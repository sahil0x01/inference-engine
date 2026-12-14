# Qwen3 inference engine

[engine.py](engine.py) runs greedy generation with a [PyTorch implementation of Qwen3](model/qwen.py). It reads the pretrained Qwen3-0.6B checkpoint directly from safetensors and uses the original tokenizer. Each step recomputes the full sequence without a KV cache. Generation applies the final normalization and vocabulary projection only at the last position.

## CPU benchmark history

MacBook Air M2, 16 GB unified memory, CPU, FP32, batch size 1. Each row reports the mean of five measured requests after two warmups.

| Version | Implementation | TTFT (ms) ↓ | TPOT (ms) ↓ | E2E (ms) ↓ | Output tokens/s ↑ | Speedup |
|---|---|---:|---:|---:|---:|---:|
| v0.1 | Full sequence, no KV cache | 156.41 | 155.04 | 4652.43 | 6.45 | 1.00× |
| v0.2 | Custom Qwen3, last-position projection | 137.49 | 140.08 | 4199.92 | 7.15 | 1.11× |

The prompt `The capital of France is` contains 5 tokens. All runs generated 30 tokens. In v0.1 the first token took 156 ms on average. The remaining 29 took about 4.50 seconds combined, or 96.6% of generation time.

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

<details>
<summary>v0.2 measured runs</summary>

| Run | TTFT (ms) | TPOT (ms) | E2E (ms) | Output tokens/s |
|---|---:|---:|---:|---:|
| 1 | 153.64 | 146.49 | 4401.77 | 6.82 |
| 2 | 129.47 | 137.89 | 4128.31 | 7.27 |
| 3 | 130.22 | 143.48 | 4291.28 | 6.99 |
| 4 | 137.25 | 136.29 | 4089.63 | 7.34 |
| 5 | 136.88 | 136.27 | 4088.63 | 7.34 |

</details>

The v0.1 baseline used the Transformers forward pass at commit `4fbe626`. The v0.2 measurements include both the custom forward pass and the smaller output projection. The comparison does not isolate their individual effects.

## Run the engine and benchmark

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

The suite compares greedy token IDs against Hugging Face on five prompts, checks zero and one-token limits, and forces EOS to verify early stopping. The tests load an independent Transformers model, check tied weights and compare full and last-position logits on a two-sequence batch with absolute and relative tolerances of 1e-4. The reference uses `use_model_defaults=False` to keep Qwen's sampling defaults from overriding greedy decoding.
