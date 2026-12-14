from statistics import mean
from time import perf_counter

import torch

from generation import generate


def create_input_ids(input_length, device="cuda"):
    generator = torch.Generator().manual_seed(42)
    ids = torch.randint(0, 150000, (1, input_length), generator=generator)
    return ids.to(device)


def benchmark_workload(
    model,
    input_ids,
    max_new_tokens,
    *,
    eos_token_id=None,
    warmup_runs=2,
    benchmark_runs=5,
    show_stages=False,
):
    print(f"Input tokens: {input_ids.shape[1]}")
    print(f"Max output tokens: {max_new_tokens}")
    print("\nWarming up...")

    for i in range(warmup_runs):
        generate(
            model=model,
            input_ids=input_ids,
            eos_token_id=eos_token_id,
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
            eos_token_id=eos_token_id,
            max_new_tokens=max_new_tokens,
            token_times=token_times,
        )

        torch.cuda.synchronize()

        num_tokens = generated_ids.shape[1]

        if len(token_times) != num_tokens:
            raise RuntimeError("Missing token timestamps")
        if eos_token_id is None and num_tokens != max_new_tokens:
            raise RuntimeError("Fixed-length workload stopped early")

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

    summary = {
        "input_tokens": input_ids.shape[1],
        "output_tokens": num_tokens,
        "ttft": avg_ttft,
        "tpot": avg_tpot,
        "e2e": avg_e2e,
        "throughput": avg_tps,
        "peak_memory": peak_memory,
        "itl_p50": p50,
        "itl_p90": p90,
        "itl_p99": p99,
    }

    if not show_stages:
        return summary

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

    return summary


def benchmark_static(model, *, sizes=(1, 2, 4, 8, 16, 32), length=5, budget=30, use_cache=False):
    from static_batch import StaticBatcher

    prompts = create_input_ids(max(sizes) * length, device="cpu").view(-1, length).tolist()
    rows = []
    for size in sizes:
        elapsed, first, peaks = [], [], []
        for trial in range(7):
            batcher = StaticBatcher(model, size, pad_token_id=0, use_cache=use_cache)
            requests = [batcher.submit(prompt, budget) for prompt in prompts[:size]]
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = perf_counter()
            initial = batcher.step()
            first_time = perf_counter() - start
            count = len(initial) + sum(1 for event in batcher.stream())
            torch.cuda.synchronize()
            duration = perf_counter() - start
            if count != size * budget or any(len(r.output) != budget for r in requests):
                raise RuntimeError("Unexpected output count")
            if trial >= 2:
                first.append(first_time)
                elapsed.append(duration)
                peaks.append(torch.cuda.max_memory_allocated() / 1024**3)
        tps = size * budget / mean(elapsed)
        row = {
            "size": size,
            "input": length,
            "output": budget,
            "cached": use_cache,
            "tpot_ms": (mean(elapsed) - mean(first)) * 1000 / (budget - 1),
            "ttft_ms": mean(first) * 1000,
            "e2e_ms": mean(elapsed) * 1000,
            "tokens_per_second": tps,
            "per_request": tps / size,
            "speedup": tps / rows[0]["tokens_per_second"] if rows else 1.0,
            "peak_gib": max(peaks),
        }
        print({k: round(v, 4) for k, v in row.items()})
        rows.append(row)
    return rows

@torch.inference_mode()
def check_gpu_cache(model):
    from model.kv_cache import KVCache

    ids = create_input_ids(128).view(2, 64)
    cache = KVCache(model, 2, 68)
    for step in range(5):
        expected = model(ids, last_only=True)
        actual = model(ids if not step else ids[:, -1:], last_only=True, cache=cache)
        similarity = torch.nn.functional.cosine_similarity(
            expected.float(), actual.float(), dim=-1
        ).min().item()
        agreement = torch.equal(expected.argmax(-1), actual.argmax(-1))
        print(f"Step {step}: min logit cosine={similarity:.6f}, greedy match={agreement}")
        if not similarity >= 0.999:
            raise RuntimeError("GPU cache logits diverged")
        ids = torch.cat((ids, expected.argmax(-1)), dim=1)


def compare_cache(model):
    check_gpu_cache(model)
    results = []
    for length, budget, sizes in [(5, 30, (1, 8, 32)), (512, 128, (1, 8)), (1024, 128, (1,))]:
        for size in sizes:
            pair = []
            for cached in (False, True):
                row = benchmark_static(
                    model, length=length, budget=budget, sizes=(size,), use_cache=cached
                )[0]
                pair.append(row)
            results.append(pair)
    return results


def benchmark_continuous(model, *, token_budget=None, compare_ragged=False, compare_paged=False):
    from statistics import median
    from time import sleep

    from continuous_batch import ContinuousBatcher
    from static_batch import StaticBatcher

    lengths = (32, 128, 64, 128) if token_budget is None else (256, 1024, 384, 768)
    width = max(lengths)
    prompts = create_input_ids(16 * width, device="cpu").view(16, width).tolist()
    budgets = (4, 32, 8, 24)
    workload = [
        (0.12 * (i // 2), prompt[:lengths[i % 4]], budgets[i % 4])
        for i, prompt in enumerate(prompts)
    ]
    capacity = max(len(prompt) + budget - 1 for _, prompt, budget in workload)

    def run(mode):
        if mode == "static":
            scheduler = StaticBatcher(model, 4, pad_token_id=0, use_cache=True)
        else:
            scheduler = ContinuousBatcher(
                model, 4, pad_token_id=0, capacity=capacity,
                token_budget=token_budget if mode in ("chunked", "ragged", "paged") else None,
                ragged=mode == "ragged",
                num_pages=224 if mode == "paged" else None,
            )
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        sent = 0
        times = [[] for _ in workload]
        count = 0
        while sent < len(workload) or scheduler.active or scheduler.waiting:
            now = perf_counter() - start
            while sent < len(workload) and workload[sent][0] <= now:
                _, prompt, budget = workload[sent]
                scheduler.submit(prompt, budget)
                sent += 1
            if not scheduler.active and not scheduler.waiting:
                sleep(max(0, workload[sent][0] - (perf_counter() - start)))
                continue
            events = scheduler.step()
            emitted = perf_counter() - start
            for event in events:
                times[event.request_id].append(emitted)
                count += 1

        if any(len(timestamps) != budget for timestamps, (_, _, budget) in zip(times, workload)):
            raise RuntimeError("Unexpected generated token count")
        ttft = [(timestamps[0] - job[0]) * 1000 for timestamps, job in zip(times, workload)]
        e2e = [(timestamps[-1] - job[0]) * 1000 for timestamps, job in zip(times, workload)]
        gaps = [
            (later - earlier) * 1000
            for timestamps in times
            for earlier, later in zip(timestamps, timestamps[1:])
        ]
        return {
            "tps": count / max(t[-1] for t in times),
            "ttft_ms": median(ttft),
            "e2e_ms": median(e2e),
            "itl_p99_ms": torch.quantile(torch.tensor(gaps), 0.99).item(),
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
            "preemptions": getattr(scheduler, "preemptions", 0),
        }

    if compare_paged:
        check_gpu_paged(model)
        results = {"ragged": [], "paged": []}
    elif compare_ragged:
        check_gpu_ragged(model)
        results = {"chunked": [], "ragged": []}
    elif token_budget is None:
        results = {"static": [], "continuous": []}
    else:
        check_gpu_chunk(model)
        results = {"continuous": [], "chunked": []}
    for trial in range(4):
        modes = tuple(results)
        for mode in modes if trial % 2 == 0 else reversed(modes):
            result = run(mode)
            print(mode, trial, result, flush=True)
            if trial:
                results[mode].append(result)
    return {
        mode: {name: mean(row[name] for row in runs) for name in runs[0]}
        for mode, runs in results.items()
    }

@torch.inference_mode()
def check_gpu_chunk(model):
    from model.slot_cache import SlotCache

    ids = create_input_ids(64)
    cache = SlotCache(model, 1, 64)
    model(ids[:, :31], cache=cache.step([0], [31], decoding=False))
    actual = model(ids[:, 31:], cache=cache.step([0], [33], decoding=False, starts=[31]))
    expected = model(ids)[:, 31:]
    similarity = torch.nn.functional.cosine_similarity(
        expected.float(), actual.float(), dim=-1
    ).min().item()
    print(f"Resumed chunk minimum logit cosine: {similarity:.6f}")
    if not similarity >= 0.999:
        raise RuntimeError("Chunked prefill logits diverged")

@torch.inference_mode()
def check_gpu_ragged(model):
    from model.ragged import RaggedStep
    from model.slot_cache import SlotCache

    a, b = create_input_ids(128).view(2, 64).unbind()
    cache = SlotCache(model, 2, 64)
    model.forward_packed(
        torch.cat((a[:63], b[:31])), RaggedStep(cache, [1, 0], [0, 0], [63, 31])
    )
    step = RaggedStep(cache, [1, 0], [63, 31], [1, 33])
    actual = model.forward_packed(torch.cat((a[63:], b[31:])), step)
    expected = model(torch.stack((a, b)), last_only=True)
    similarity = torch.nn.functional.cosine_similarity(
        expected.float(), actual.float(), dim=-1
    ).min().item()
    matches = torch.equal(actual.argmax(-1), expected.argmax(-1))
    print(f"FlashAttention mixed tick: min logit cosine={similarity:.6f}, greedy match={matches}")
    if not similarity >= 0.999:
        raise RuntimeError("Ragged FlashAttention logits diverged")

@torch.inference_mode()
def check_gpu_paged(model):
    from model.paged_cache import PagedKVCache

    a = create_input_ids(33).flatten()
    b = create_input_ids(16).flatten()
    cache = PagedKVCache(model, capacity=33, page_size=16, num_pages=4)
    cache.reserve(0, 32)
    cache.reserve(1, 16)
    first_ids = torch.cat((a[:32], b[:8]))
    model.forward_packed(first_ids, cache.step([0, 1], [0, 0], [32, 8]))
    cache.reserve(0, 33)
    assert cache.tables[0] == [0, 1, 3]
    actual = model.forward_packed(
        torch.cat((a[-1:], b[8:])), cache.step([0, 1], [32, 8], [1, 8])
    )
    expected = torch.cat((model(a[None], last_only=True), model(b[None], last_only=True)))
    similarity = torch.nn.functional.cosine_similarity(
        expected.float(), actual.float(), dim=-1
    ).min().item()
    matches = torch.equal(actual.argmax(-1), expected.argmax(-1))
    print(f"Paged FlashAttention boundary: min logit cosine={similarity:.6f}, greedy match={matches}")
    if not similarity >= 0.999 or not matches:
        raise RuntimeError("Paged FlashAttention disagrees with contiguous reference")


def benchmark_prefix(model):
    from statistics import median

    from continuous_batch import ContinuousBatcher

    prefix = create_input_ids(768, device="cpu").flatten().tolist()
    suffixes = create_input_ids(16 * 48 + 1, device="cpu").flatten().tolist()
    prompts = [prefix + suffixes[i:i + 48] for i in range(0, 16 * 48, 48)]
    output_count = 24

    def make(enabled):
        return ContinuousBatcher(
            model, 8, 0, capacity=1024, token_budget=512,
            num_pages=512, page_size=16, prefix_cache=enabled,
        )

    def prime(scheduler):
        scheduler.submit(prefix + [suffixes[-1]], 1)
        list(scheduler.stream())

    reference = make(False)
    expected = reference.submit(prompts[0], 4)
    list(reference.stream())
    cached = make(True)
    prime(cached)
    before = cached.cache.hit_tokens
    actual = cached.submit(prompts[0], 4)
    list(cached.stream())
    if cached.cache.hit_tokens - before != len(prefix) or actual.output != expected.output:
        raise RuntimeError("GPU prefix reuse failed the token parity check")
    print(f"GPU prefix check: {len(prefix)} cached tokens, 4 greedy IDs matched", flush=True)
    del reference, cached

    def run(mode):
        scheduler = make(mode != "off")
        if mode == "warm":
            prime(scheduler)
        hits_before = getattr(scheduler.cache, "hit_tokens", 0)
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        requests = [scheduler.submit(prompt, output_count) for prompt in prompts]
        first = {}
        while scheduler.waiting or scheduler.active:
            events = scheduler.step()
            timestamp = perf_counter() - start
            for event in events:
                first.setdefault(event.request_id, timestamp)
        torch.cuda.synchronize()
        elapsed = perf_counter() - start
        if any(len(request.output) != output_count for request in requests):
            raise RuntimeError("Unexpected output count")
        hits = getattr(scheduler.cache, "hit_tokens", 0) - hits_before
        return {
            "tps": len(requests) * output_count / elapsed,
            "ttft_ms": median(first.values()) * 1000,
            "hit_tokens": hits,
            "hit_pct": hits * 100 / sum(map(len, prompts)),
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
        }

    results = {mode: [] for mode in ("off", "cold", "warm")}
    for trial in range(4):
        modes = tuple(results)
        for mode in modes if trial % 2 == 0 else reversed(modes):
            row = run(mode)
            print(mode, trial, {key: round(value, 3) for key, value in row.items()}, flush=True)
            if trial:
                results[mode].append(row)
    return {
        mode: {key: mean(row[key] for row in rows) for key in rows[0]}
        for mode, rows in results.items()
    }


def benchmark_cuda_graphs(model):
    from statistics import median
    from time import sleep

    from continuous_batch import ContinuousBatcher

    def make(mode, *, batch_size=8, token_budget=256, buckets=(1, 2, 4, 8)):
        scheduler = ContinuousBatcher(
            model, batch_size, 0, capacity=1024, token_budget=token_budget,
            num_pages=512, page_size=16, prefix_cache=True,
        )
        setup_ms = 0
        if mode != "paged":
            start = perf_counter()
            scheduler.enable_cuda_decode(buckets, replay=mode == "graph")
            torch.cuda.synchronize()
            setup_ms = (perf_counter() - start) * 1000
        return scheduler, setup_ms

    prompts_and_budgets = [
        ([785, 6722, 315, 9625, 374], 6),
        ([785, 6722, 315, 11506, 374], 5),
        ([576, 5356, 596, 2457], 4),
        ([785, 6722, 315, 9625, 374], 3),
        ([785, 6722, 315, 11506, 374], 2),
    ]
    outputs = []
    for mode in ("paged", "graph"):
        scheduler, _ = make(mode, batch_size=5, token_budget=8, buckets=(1, 2, 4))
        requests = [scheduler.submit(ids, budget) for ids, budget in prompts_and_budgets]
        list(scheduler.stream())
        outputs.append([r.output for r in requests])
        if mode == "graph" and not (scheduler.decode_wrapper_steps and scheduler.mixed_steps):
            raise RuntimeError("Correctness run did not exercise both replay and mixed fallback")
    if outputs[0] != outputs[1]:
        raise RuntimeError(f"Graph and paged eager token IDs differ: {outputs}")
    print("GPU graph check: identical greedy outputs across replay, padding and mixed ticks", flush=True)
    del scheduler

    def run(scheduler, workload):
        start_id = scheduler.next_id
        before = scheduler.decode_wrapper_steps
        mixed_before = scheduler.mixed_steps
        sent = 0
        ticks = 0
        times = [[] for _ in workload]
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        while sent < len(workload) or scheduler.active or scheduler.waiting:
            now = perf_counter() - start
            while sent < len(workload) and workload[sent][0] <= now:
                _, prompt, budget = workload[sent]
                scheduler.submit(prompt, budget)
                sent += 1
            if not scheduler.active and not scheduler.waiting:
                sleep(max(0, workload[sent][0] - (perf_counter() - start)))
                continue
            events = scheduler.step()
            timestamp = perf_counter() - start
            for event in events:
                times[event.request_id - start_id].append(timestamp)
            ticks += 1
        torch.cuda.synchronize()
        if any(len(actual) != budget for actual, (_, _, budget) in zip(times, workload)):
            raise RuntimeError("Unexpected generated token count")
        gaps = [b - a for row in times for a, b in zip(row, row[1:])]
        return {
            "tps": sum(map(len, times)) / max(row[-1] for row in times),
            "ttft": median(row[0] - request[0] for row, request in zip(times, workload)) * 1000,
            "tpot": median((row[-1] - row[0]) / (len(row) - 1) for row in times) * 1000,
            "itl_p99": torch.quantile(torch.tensor(gaps), 0.99).item() * 1000,
            "eligible_pct": (scheduler.decode_wrapper_steps - before) / ticks * 100,
            "mixed_pct": (scheduler.mixed_steps - mixed_before) / ticks * 100,
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
        }

    prompts = create_input_ids(16 * 512, device="cpu").view(16, 512).tolist()
    workloads = {
        "decode_heavy": [(0, prompt[:256], 48) for prompt in prompts],
        "staggered": [(0.2 * i, prompt[:128 + (i % 4) * 128], 24) for i, prompt in enumerate(prompts)],
    }
    results = {}
    for mode in ("paged", "decode_eager", "graph"):
        scheduler, setup_ms = make(mode)
        results[mode] = {}
        for workload_name, workload in workloads.items():
            run(scheduler, workload)
            trials = []
            for trial in range(3):
                row = run(scheduler, workload)
                print(mode, workload_name, trial + 1, {k: round(v, 3) for k, v in row.items()}, flush=True)
                trials.append(row)
            results[mode][workload_name] = {
                key: (max if key == "peak_gib" else mean)(r[key] for r in trials)
                for key in trials[0]
            }
        results[mode]["setup_ms"] = setup_ms
        del scheduler
    return results


def benchmark_overlap(model):
    from random import Random
    from statistics import median
    from time import sleep

    from overlap_batch import OverlapBatcher

    def make(overlap, *, eos=None, slots=8, token_budget=256):
        scheduler = OverlapBatcher(
            model, slots, 0, eos, capacity=1024, token_budget=token_budget,
            num_pages=512, page_size=16, prefix_cache=True, overlap=overlap,
        )
        scheduler.enable_cuda_decode((1, 2, 4, 8) if slots == 8 else (1, 2))
        return scheduler

    outputs = []
    for overlap in (False, True):
        scheduler = make(overlap, eos=12095, slots=2, token_budget=8)
        requests = [
            scheduler.submit([785, 6722, 315, 9625, 374], 5),
            scheduler.submit([785, 6722, 315, 11506, 374], 6),
            scheduler.submit([576, 5356, 596, 2457], 4),
        ]
        events = list(scheduler.stream())
        outputs.append([r.output for r in requests])
        if len(events) != sum(len(r.output) for r in requests):
            raise RuntimeError("Unexpected emitted tokens")
        if overlap and not (scheduler.overlapped_steps and scheduler.discarded_tokens):
            raise RuntimeError("GPU parity case did not exercise overlap and EOS discard")
    if outputs[0] != outputs[1] or outputs[0][0] != [12095]:
        raise RuntimeError(f"Overlap output mismatch: {outputs}")
    print("GPU overlap check: identical tokens, speculative EOS output discarded", flush=True)
    del scheduler

    rng = Random(42)
    prefix = [rng.randrange(150000) for _ in range(512)]
    prompts = [prefix + [rng.randrange(150000) for _ in range(n)]
               for n in (32, 128, 64, 96) * 4]
    output_count = 48
    extra = rng.randrange(150000)

    def run(scheduler, rate):
        offsets = [index / rate for index in range(len(prompts))]
        first_id = scheduler.next_id
        times = [[] for _ in prompts]
        submitted = 0
        overlap_before = scheduler.overlapped_steps
        mixed_before = scheduler.mixed_steps
        launch_before = scheduler.launch_index
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        start = perf_counter()
        while submitted < len(prompts) or scheduler.waiting or scheduler.active:
            now = perf_counter() - start
            while submitted < len(prompts) and offsets[submitted] <= now:
                scheduler.submit(prompts[submitted], output_count)
                submitted += 1
            if not scheduler.waiting and not scheduler.active:
                sleep(max(0, offsets[submitted] - (perf_counter() - start)))
                continue
            events = scheduler.step()
            timestamp = perf_counter() - start
            for event in events:
                times[event.request_id - first_id].append(timestamp)
        launches = scheduler.launch_index - launch_before
        if any(len(row) != output_count for row in times):
            raise RuntimeError("Unexpected generated length")
        gaps = [(b - a) * 1000 for row in times for a, b in zip(row, row[1:])]
        return {
            "tps": len(prompts) * output_count / max(row[-1] for row in times),
            "ttft_ms": median(row[0] - arrival for row, arrival in zip(times, offsets)) * 1000,
            "tpot_ms": median((row[-1] - row[0]) / (len(row) - 1) for row in times) * 1000,
            "itl_p99_ms": torch.quantile(torch.tensor(gaps), 0.99).item(),
            "overlap_pct": (scheduler.overlapped_steps - overlap_before) / launches * 100,
            "mixed_pct": (scheduler.mixed_steps - mixed_before) / launches * 100,
            "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
        }

    results = {}
    for overlap in (False, True):
        mode = "overlap" if overlap else "serial"
        scheduler = make(overlap)
        scheduler.submit(prefix + [extra], 1)
        list(scheduler.stream())
        results[mode] = {}
        for rate in (1.8, 8):
            run(scheduler, rate)
            trials = []
            for trial in range(3):
                row = run(scheduler, rate)
                print(mode, rate, trial + 1, {key: round(value, 3) for key, value in row.items()}, flush=True)
                trials.append(row)
            results[mode][str(rate)] = {
                key: (max if key == "peak_gib" else mean)(row[key] for row in trials)
                for key in trials[0]
            }
        del scheduler
    return results
