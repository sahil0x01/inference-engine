import modal

app = modal.App("inference-engine")

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch==2.15.0",
        "transformers==4.57.6",
        "huggingface_hub==0.36.2",
        "safetensors",
        "numpy",
    )
    .add_local_python_source("model", "generation")
)

volume = modal.Volume.from_name(
    "inference-model-weights",
    create_if_missing=True,
)

MODEL_ID = "Qwen/Qwen3-0.6B"
MODEL_DIR = "/models/qwen3-0.6b"


@app.function(
    image=image,
    volumes={"/models": volume},
    timeout=600,
)
def download_model():
    from pathlib import Path

    from huggingface_hub import snapshot_download

    model_dir = Path(MODEL_DIR)

    snapshot_download(
        repo_id=MODEL_ID,
        local_dir=model_dir,
        allow_patterns=[
            "config.json",
            "generation_config.json",
            "model.safetensors",
            "tokenizer.json",
            "tokenizer_config.json",
            "vocab.json",
            "merges.txt",
        ],
    )

    volume.commit()

    print("Model downloaded successfully")

    for file in model_dir.iterdir():
        if file.is_file():
            size = file.stat().st_size / (1024**2)
            print(f"{file.name}: {size:.2f} MiB")


@app.function(
    image=image,
    gpu="L4",
    timeout=300,
)
def check_gpu():
    import torch

    print(f"PyTorch version: {torch.__version__}")
    print(f"CUDA available: {torch.cuda.is_available()}")
    print(f"CUDA version: {torch.version.cuda}")
    print(f"GPU name: {torch.cuda.get_device_name(0)}")
    print(f"BF16 supported: {torch.cuda.is_bf16_supported()}")

    properties = torch.cuda.get_device_properties(0)

    print(f"Total VRAM: {properties.total_memory / 1024**3:.2f} GiB")

    x = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)

    y = torch.randn(4096, 4096, device="cuda", dtype=torch.bfloat16)

    z = x @ y

    torch.cuda.synchronize()

    print(f"Output shape: {z.shape}")
    print(f"Output device: {z.device}")
    print(f"Output dtype: {z.dtype}")


@app.function(
    image=image,
    gpu="L4",
    volumes={"/models": volume},
    timeout=600,
)
def run_inference():
    import torch

    from transformers import AutoTokenizer
    from model.qwen import Qwen3

    device = "cuda"
    dtype = torch.bfloat16

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Precision: {dtype}")

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

    model = Qwen3.load(MODEL_DIR, device=device, dtype=dtype)

    print("Model loaded successfully")

    print(f"Model device: {next(model.parameters()).device}")
    print(f"Model dtype: {next(model.parameters()).dtype}")

    allocated = torch.cuda.memory_allocated()
    reserved = torch.cuda.memory_reserved()

    free, total = torch.cuda.mem_get_info()

    print("\nGPU Memory After Model Loading")

    print(f"Allocated: {allocated / 1024**3:.3f} GiB")
    print(f"Reserved:  {reserved / 1024**3:.3f} GiB")
    print(f"Free:      {free / 1024**3:.3f} GiB")
    print(f"Total:     {total / 1024**3:.3f} GiB")

    prompt = "The capital of France is"

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    print(f"\nInput IDs: {input_ids}")
    print(f"Input device: {input_ids.device}")
    print(f"Input shape: {input_ids.shape}")

    torch.cuda.reset_peak_memory_stats()

    with torch.inference_mode():
        logits = model(input_ids, last_only=True)

        next_token_id = torch.argmax(logits[:, -1, :], dim=-1)

    torch.cuda.synchronize()

    next_token = tokenizer.decode(next_token_id.tolist())

    print(f"\nLogits shape: {logits.shape}")
    print(f"Logits dtype: {logits.dtype}")
    print(f"Next token ID: {next_token_id.item()}")
    print(f"Next token: {next_token!r}")

    peak = torch.cuda.max_memory_allocated()

    print(f"Peak memory: {peak / 1024**3:.3f} GiB")


@app.function(
    image=image,
    gpu="L4",
    volumes={"/models": volume},
    timeout=600,
)
def benchmark_gpu():
    import torch

    from time import perf_counter
    from statistics import mean
    from transformers import AutoTokenizer

    from model.qwen import Qwen3
    from generation import generate

    device = "cuda"
    dtype = torch.bfloat16

    prompt = "The capital of France is"
    max_new_tokens = 30
    warmup_runs = 2
    benchmark_runs = 5

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)

    model = Qwen3.load(MODEL_DIR, device=device, dtype=dtype)

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to(device)

    print(f"GPU: {torch.cuda.get_device_name(0)}")
    print(f"Precision: {dtype}")
    print(f"Input tokens: {input_ids.shape[1]}")
    print(f"Max output tokens: {max_new_tokens}")

    print("\nWarming up...")

    for i in range(warmup_runs):
        generate(
            model=model,
            input_ids=input_ids,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=max_new_tokens,
        )

        torch.cuda.synchronize()

        print(f"Warmup {i + 1}/{warmup_runs} complete")
    print("\nRunning benchmarks...")

    results = []

    for i in range(benchmark_runs):
        token_times = []

        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()

        start = perf_counter()

        generated_ids = generate(
            model=model,
            input_ids=input_ids,
            eos_token_id=tokenizer.eos_token_id,
            max_new_tokens=max_new_tokens,
            token_times=token_times,
        )

        torch.cuda.synchronize()

        num_tokens = generated_ids.shape[1]

        assert len(token_times) == num_tokens

        if num_tokens < 2:
            raise ValueError("Need at least two generated tokens")

        ttft = token_times[0] - start

        e2e = token_times[-1] - start

        tpot = (e2e - ttft) / (num_tokens - 1)

        throughput = num_tokens / e2e

        peak_memory = torch.cuda.max_memory_allocated() / 1024**3
        itl = [
            (token_times[j] - token_times[j - 1]) * 1000
            for j in range(1, len(token_times))
        ]
        results.append(
            {
                "ttft": ttft * 1000,
                "tpot": tpot * 1000,
                "e2e": e2e * 1000,
                "throughput": throughput,
                "peak_memory": peak_memory,
                "itl": itl,
            }
        )

        print(
            f"Run {i + 1} | "
            f"TTFT: {ttft * 1000:.2f} ms | "
            f"TPOT: {tpot * 1000:.2f} ms | "
            f"E2E: {e2e * 1000:.2f} ms | "
            f"TPS: {throughput:.2f} | "
            f"Memory: {peak_memory:.3f} GiB | "
            f"Tokens: {num_tokens}"
        )
    avg_ttft = mean(r["ttft"] for r in results)
    avg_tpot = mean(r["tpot"] for r in results)
    avg_e2e = mean(r["e2e"] for r in results)
    avg_tps = mean(r["throughput"] for r in results)

    peak_memory = max(r["peak_memory"] for r in results)

    all_itl = [latency for result in results for latency in result["itl"]]

    itl_tensor = torch.tensor(all_itl)

    p50 = torch.quantile(itl_tensor, 0.50).item()
    p90 = torch.quantile(itl_tensor, 0.90).item()
    p99 = torch.quantile(itl_tensor, 0.99).item()

    print("\n===== GPU Benchmark Results =====")

    print(f"Average TTFT: {avg_ttft:.2f} ms")
    print(f"Average TPOT: {avg_tpot:.2f} ms")
    print(f"Average E2E: {avg_e2e:.2f} ms")
    print(f"Average TPS: {avg_tps:.2f} tokens/sec")
    print(f"Peak GPU memory: {peak_memory:.3f} GiB")

    print("\n===== Inter-Token Latency =====")

    print(f"ITL p50: {p50:.2f} ms")
    print(f"ITL p90: {p90:.2f} ms")
    print(f"ITL p99: {p99:.2f} ms")

    print("\n===== Decode latency by generation stage =====")

    min_steps = min(len(r["itl"]) for r in results)

    for start_idx in range(0, min_steps, 5):
        end_idx = min(start_idx + 5, min_steps)

        latencies = [
            latency
            for result in results
            for latency in result["itl"][start_idx:end_idx]
        ]

        print(f"Tokens {start_idx + 2}-{end_idx + 1}: " f"{mean(latencies):.2f} ms")


@app.local_entrypoint()
def main(action: str = "check"):
    if action == "check":
        check_gpu.remote()

    elif action == "download":
        download_model.remote()

    elif action == "generate":
        run_inference.remote()

    elif action == "benchmark":
        benchmark_gpu.remote()

    else:
        raise ValueError(f"Unknown action: {action}")
