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
    .add_local_python_source("model", "generation", "gpu_benchmark", "static_batch", "continuous_batch")
)

paged_image = (
    modal.Image.from_registry("nvidia/cuda:13.2.0-devel-ubuntu22.04", add_python="3.11")
    .apt_install("build-essential")
    .pip_install(
        "torch==2.15.0", "transformers==4.57.6", "huggingface_hub==0.36.2",
        "safetensors", "numpy", "flashinfer-python==0.7.7", "ninja",
    )
    .env({"FLASHINFER_CUDA_ARCH_LIST": "8.9", "MAX_JOBS": "4"})
    .add_local_python_source(
        "model", "generation", "gpu_benchmark", "static_batch", "continuous_batch", "overlap_batch"
    )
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
    from transformers import AutoTokenizer

    from gpu_benchmark import benchmark_workload
    from model.qwen import Qwen3

    tokenizer = AutoTokenizer.from_pretrained(MODEL_DIR, local_files_only=True)
    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    prompt = "The capital of France is"
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids.to("cuda")
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    return benchmark_workload(
        model, input_ids, 30, eos_token_id=tokenizer.eos_token_id, show_stages=True
    )


@app.function(image=image, gpu="L4", volumes={"/models": volume}, timeout=900)
def benchmark_context():
    import torch

    from gpu_benchmark import benchmark_workload, create_input_ids
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    workloads = [(5, 30), (128, 128), (512, 128), (1024, 128)]
    return [
        benchmark_workload(model, create_input_ids(length), budget)
        for length, budget in workloads
    ]


@app.function(image=image, gpu="L4", volumes={"/models": volume}, timeout=600)
def run_static():
    import torch

    from gpu_benchmark import benchmark_static
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    return benchmark_static(model)


@app.function(image=image, gpu="L4", volumes={"/models": volume}, timeout=1200)
def run_cache():
    import torch

    from gpu_benchmark import compare_cache
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    return compare_cache(model)


@app.function(image=image, gpu="L4", volumes={"/models": volume}, timeout=600)
def run_continuous(token_budget=None, compare_ragged=False):
    import torch

    from gpu_benchmark import benchmark_continuous
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    return benchmark_continuous(
        model, token_budget=token_budget, compare_ragged=compare_ragged
    )


@app.function(image=paged_image, gpu="L4", volumes={"/models": volume}, timeout=1200)
def run_paged():
    import torch

    from gpu_benchmark import benchmark_continuous
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    return benchmark_continuous(model, token_budget=256, compare_paged=True)


@app.function(
    image=paged_image.add_local_python_source("stage06_benchmark"),
    gpu="L4",
    volumes={"/models": volume},
    timeout=1800,
)
def run_stage06_comparison():
    from stage06_benchmark import compare_stage06

    return compare_stage06(MODEL_DIR)


@app.function(image=paged_image, gpu="L4", volumes={"/models": volume}, timeout=1200)
def run_prefix():
    import torch

    from gpu_benchmark import benchmark_prefix
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    return benchmark_prefix(model)


@app.function(image=paged_image, gpu="L4", volumes={"/models": volume}, timeout=1200)
def run_cuda_graphs():
    import torch

    from gpu_benchmark import benchmark_cuda_graphs
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    return benchmark_cuda_graphs(model)


@app.function(image=paged_image, gpu="L4", volumes={"/models": volume}, timeout=1200)
def run_overlap():
    import torch

    from gpu_benchmark import benchmark_overlap
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}")
    return benchmark_overlap(model)


@app.function(
    image=paged_image.add_local_python_source("compile_benchmark"),
    gpu="L4", volumes={"/models": volume}, timeout=1800, cpu=8,
)
def run_compile():
    import torch

    from compile_benchmark import benchmark_compile
    from model.qwen import Qwen3

    model = Qwen3.load(MODEL_DIR, device="cuda", dtype=torch.bfloat16)
    print(f"GPU: {torch.cuda.get_device_name(0)}, precision: {torch.bfloat16}", flush=True)
    return benchmark_compile(model)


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

    elif action == "cache":
        pairs = run_cache.remote()
        print("Batch Input Output   TPS off   TPS on   Speedup   TPOT off/on ms   Peak off/on GiB")
        for off, on in pairs:
            ratio = on["tokens_per_second"] / off["tokens_per_second"]
            print(
                f"{on['size']:5} {on['input']:5} {on['output']:6} "
                f"{off['tokens_per_second']:9.2f} {on['tokens_per_second']:8.2f} "
                f"{ratio:8.2f}x {off['tpot_ms']:7.2f}/{on['tpot_ms']:.2f} "
                f"{off['peak_gib']:9.3f}/{on['peak_gib']:.3f}"
            )

    elif action == "compare-stage06":
        for implementation, results in run_stage06_comparison.remote().items():
            for cap, row in results.items():
                print(implementation, cap, {key: round(value, 3) for key, value in row.items()})

    elif action == "compile":
        for key, value in run_compile.remote().items():
            print(key, value)

    elif action == "overlap":
        for mode, rows in run_overlap.remote().items():
            print(mode, rows)

    elif action == "graphs":
        for mode, rows in run_cuda_graphs.remote().items():
            print(mode, rows)

    elif action == "prefix":
        for mode, row in run_prefix.remote().items():
            print(mode, {key: round(value, 3) for key, value in row.items()})

    elif action == "paged":
        for mode, row in run_paged.remote().items():
            print(mode, {key: round(value, 3) for key, value in row.items()})

    elif action in ("continuous", "chunked", "ragged"):
        budget = None if action == "continuous" else 256
        for mode, row in run_continuous.remote(budget, action == "ragged").items():
            print(mode, {key: round(value, 3) for key, value in row.items()})

    elif action == "static":
        rows = run_static.remote()
        print("Batch  TTFT(ms)   E2E(ms)  Total TPS  TPS/user  Speedup  Peak GiB")
        for row in rows:
            print(
                f"{row['size']:5} {row['ttft_ms']:9.2f} {row['e2e_ms']:9.2f} "
                f"{row['tokens_per_second']:10.2f} {row['per_request']:9.2f} "
                f"{row['speedup']:7.2f}x {row['peak_gib']:9.3f}"
            )

    elif action == "context":
        results = benchmark_context.remote()
        print("Input Output TTFT(ms) TPOT(ms)   TPS    E2E(ms)  Peak(GiB)  p99(ms)")
        for row in results:
            print(
                f"{row['input_tokens']:5} {row['output_tokens']:6} "
                f"{row['ttft']:8.2f} {row['tpot']:8.2f} {row['throughput']:6.2f} "
                f"{row['e2e']:10.2f} {row['peak_memory']:9.3f} {row['itl_p99']:8.2f}"
            )

    else:
        raise ValueError(f"Unknown action: {action}")
