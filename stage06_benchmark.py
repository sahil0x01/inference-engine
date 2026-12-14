import hashlib
import json
import random
import subprocess
import sys
import tarfile
from pathlib import Path
from statistics import mean, median
from tempfile import TemporaryDirectory
from time import perf_counter
from urllib.request import urlretrieve

import torch


UPSTREAM = "c6ec1e93ea984cc39d7e8feae30d9f64b78b0060"
ARCHIVE_HASH = "4260f0253280d475800820844cd12f53bbe505f9988fb3b92a2e4841537e1e8d"
PAGES = 2048
PAGE_SIZE = 16
TOKEN_BUDGET = 512
CONCURRENCY = (4, 8, 16, 32, 48)
OUTPUT_TOKENS = 64
REQUESTS = 48
CAPACITY = 1024


def workload():
    rng = random.Random(384)
    return [[rng.randrange(150000) for _ in range(rng.randint(102, 922))]
            for _ in range(REQUESTS)]


def factory(implementation, weights, upstream):
    if implementation == "ours":
        from continuous_batch import ContinuousBatcher
        from model.qwen import Qwen3

        model = Qwen3.load(weights, device="cuda", dtype=torch.bfloat16)

        def create(cap):
            engine = ContinuousBatcher(
                model, cap, 0, capacity=CAPACITY, token_budget=TOKEN_BUDGET,
                num_pages=PAGES, page_size=PAGE_SIZE,
            )
            return engine, engine.cache.keys.numel() * engine.cache.keys.element_size() * 2

        def enqueue(engine, prompts):
            for prompt in prompts:
                engine.submit(prompt, OUTPUT_TOKENS)

        def step(engine, pending, cap):
            return [(event.request_id, event.token_id) for event in engine.step()]

        return create, enqueue, step

    project = Path(__file__).resolve().parent
    sys.path[:] = [path for path in sys.path if Path(path).resolve() != project]
    sys.path.insert(0, str(upstream))

    import engine as upstream_engine
    from bench.types import Request
    from model.qwen3_lm import Qwen3LM
    from model.qwen import Qwen3

    if Path(upstream_engine.__file__).resolve().parent != upstream:
        raise RuntimeError("Imported the wrong upstream scheduler")

    net = Qwen3.load(weights, device="cuda", dtype=torch.bfloat16).eval()
    model = Qwen3LM(net, None, frozenset())

    def create(cap):
        engine = upstream_engine.ChunkedRaggedPaged(
            model, tok_budget=TOKEN_BUDGET, num_pages=PAGES, page_size=PAGE_SIZE
        )
        return engine, engine.cache.kv.numel() * engine.cache.kv.element_size()

    def enqueue(engine, prompts):
        pass

    def step(engine, pending, cap):
        live = len(engine.running) + len(engine.waiting_queue)
        for _ in range(min(cap - live, len(pending))):
            index, prompt = pending.popleft()
            engine.add_request(Request(index, prompt, OUTPUT_TOKENS))
        return [(event.req_id, event.token_id) for event in engine.step()]

    return create, enqueue, step


@torch.inference_mode()
def measure(adapters, prompts, cap):
    from collections import deque

    create, enqueue, step = adapters
    engine, cache_bytes = create(cap)
    if cache_bytes != 3584 * 1024**2:
        raise RuntimeError(f"Unexpected KV pool size {cache_bytes}")
    pending = deque(enumerate(prompts))
    arrivals = [[] for _ in prompts]
    remaining = len(prompts) * OUTPUT_TOKENS
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = perf_counter()
    enqueue(engine, prompts)
    steps = 0
    while remaining:
        events = step(engine, pending, cap)
        timestamp = perf_counter() - start
        for request_id, _ in events:
            arrivals[request_id].append(timestamp)
            if len(arrivals[request_id]) > OUTPUT_TOKENS:
                raise RuntimeError("Engine emitted too many tokens")
        remaining -= len(events)
        steps += 1
        if steps > 4 * (sum(map(len, prompts)) + len(prompts) * OUTPUT_TOKENS):
            raise RuntimeError("Engine stopped making progress")

    torch.cuda.synchronize()
    elapsed = perf_counter() - start
    if any(len(times) != OUTPUT_TOKENS for times in arrivals):
        raise RuntimeError("Engine returned incomplete outputs")
    return {
        "tps": len(prompts) * OUTPUT_TOKENS / elapsed,
        "seconds": elapsed,
        "ttft_ms": median(times[0] for times in arrivals) * 1000,
        "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "steps": steps,
        "kv_gib": cache_bytes / 1024**3,
    }


def worker(implementation, weights, upstream, output):
    prompts = workload()
    adapters = factory(implementation, weights, upstream)
    warm = measure(adapters, prompts[:4], 4)
    print(implementation, "warmup", warm, flush=True)
    trials = {cap: [] for cap in CONCURRENCY}
    for caps in (CONCURRENCY, tuple(reversed(CONCURRENCY))):
        for cap in caps:
            row = measure(adapters, prompts, cap)
            print(implementation, cap, {k: round(v, 3) for k, v in row.items()}, flush=True)
            trials[cap].append(row)
    output.write_text(json.dumps(trials))


def compare_stage06(weights):
    print(f"GPU: {torch.cuda.get_device_name(0)}, torch: {torch.__version__}", flush=True)
    with TemporaryDirectory() as directory:
        path = Path(directory)
        archive = path / "upstream.tar.gz"
        urlretrieve(f"https://codeload.github.com/GuyOnWifi/vllm-ladder/tar.gz/{UPSTREAM}", archive)
        if hashlib.sha256(archive.read_bytes()).hexdigest() != ARCHIVE_HASH:
            raise RuntimeError("Upstream archive checksum mismatch")
        with tarfile.open(archive) as source:
            source.extractall(path, filter="data")
        upstream = path / f"vllm-ladder-{UPSTREAM}"
        report = {}
        for implementation in ("ours", "upstream"):
            output = path / f"{implementation}.json"
            subprocess.run([
                sys.executable, "-u", str(Path(__file__).resolve()),
                implementation, str(weights), str(upstream), str(output),
            ], check=True)
            trials = json.loads(output.read_text())
            report[implementation] = {
                cap: {
                    key: (max if key == "peak_gib" else mean)(row[key] for row in rows)
                    for key in rows[0]
                }
                for cap, rows in trials.items()
            }
        return report


if __name__ == "__main__":
    name, checkpoint, upstream_repo, results = sys.argv[1:]
    worker(name, Path(checkpoint), Path(upstream_repo), Path(results))
