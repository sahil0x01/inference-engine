from random import Random
from statistics import mean, median
from time import perf_counter, sleep

import torch
from torch._dynamo.utils import counters

from model.paged_cache import PagedKVCache
from overlap_batch import OverlapBatcher


CONFIGS = (
    ("eager", False, 512, 2048, 64),
    ("compile", True, 512, 2048, 64),
    ("budget_1024", True, 1024, 2048, 64),
    ("budget_2048", True, 2048, 2048, 64),
    ("expanded", True, 2048, 4096, 128),
)


@torch.inference_mode()
def check_compiled(model):
    ids = torch.tensor(
        [785, 6722, 315, 9625, 374, 576, 5356, 596, 2457, 13, 19],
        device=model.embed_tokens.weight.device,
    )

    def run():
        cache = PagedKVCache(model, capacity=32, page_size=16, num_pages=4)
        cache.reserve(0, 7)
        cache.reserve(1, 4)
        a = model.forward_packed(ids[:6], cache.step([0, 1], [0, 0], [5, 1]))
        b = model.forward_packed(ids[6:], cache.step([0, 1], [5, 1], [2, 3]))
        return torch.cat((a, b)).float()

    start = perf_counter()
    expected = run()
    model.configure_packed_compile()
    actual = run()
    cosine = torch.nn.functional.cosine_similarity(actual, expected, dim=-1).min().item()
    same_ids = torch.equal(actual.argmax(-1), expected.argmax(-1))
    print(f"Compiled GPU parity: minimum logit cosine={cosine:.6f}, greedy match={same_ids}", flush=True)
    if cosine < 0.999 or not same_ids:
        raise RuntimeError("Compiled packed forward differs from the eager reference")
    return {"min_logit_cosine": cosine, "greedy_match": same_ids, "check_seconds": perf_counter() - start}


def make_workload(count, rate):
    rng = Random(384)
    return [
        (index / rate if rate else 0, [rng.randrange(150000) for _ in range(rng.randint(102, 922))], 64)
        for index in range(count)
    ]


def serve(scheduler, workload):
    if scheduler.active or scheduler.waiting or scheduler.pending is not None:
        raise RuntimeError("Previous run did not drain")
    scheduler.cache.prefix_index.clear()
    next_id = scheduler.next_id
    before = scheduler.launch_index
    before_graphs = scheduler.decode_wrapper_steps
    before_preemptions = scheduler.preemptions
    sent = 0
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
        emitted = perf_counter() - start
        for event in events:
            times[event.request_id - next_id].append(emitted)
    if any(len(row) != job[2] for row, job in zip(times, workload)):
        raise RuntimeError("Incomplete benchmark outputs")
    launches = scheduler.launch_index - before
    gaps = [(b - a) * 1000 for row in times for a, b in zip(row, row[1:])]
    return {
        "tps": sum(map(len, times)) / max(row[-1] for row in times),
        "ttft_ms": median(row[0] - job[0] for row, job in zip(times, workload)) * 1000,
        "tpot_ms": median((row[-1] - row[0]) / (len(row) - 1) for row in times) * 1000,
        "itl_p99_ms": torch.quantile(torch.tensor(gaps), 0.99).item(),
        "peak_gib": torch.cuda.max_memory_allocated() / 1024**3,
        "graph_pct": (scheduler.decode_wrapper_steps - before_graphs) / launches * 100,
        "steps": launches,
        "preemptions": scheduler.preemptions - before_preemptions,
    }


def benchmark_compile(model):
    parity = check_compiled(model)
    cases = {"backlog": make_workload(72, None), "low_load": make_workload(12, 1.8)}
    results = {}
    for name, compiled, budget, pages, cap in CONFIGS:
        model.configure_packed_compile("inductor" if compiled else None)
        start = perf_counter()
        scheduler = OverlapBatcher(
            model, cap, 0, capacity=1024, token_budget=budget,
            num_pages=pages, prefix_cache=True, overlap=True,
        )
        scheduler.enable_cuda_decode(tuple(2**i for i in range(cap.bit_length())))
        torch.cuda.synchronize()
        setup = perf_counter() - start

        summaries = {}
        for kind, workload in cases.items():
            if kind == "low_load" and name not in ("eager", "compile", "expanded"):
                continue
            serve(scheduler, workload)
            rows = []
            for _ in range(5):
                before = counters["stats"]["unique_graphs"]
                row = serve(scheduler, workload)
                after = counters["stats"]["unique_graphs"]
                if compiled and after != before:
                    print(name, kind, f"discarded run with {after - before} new compiled graphs", flush=True)
                    continue
                print(name, kind, {key: round(value, 3) for key, value in row.items()}, flush=True)
                rows.append(row)
                if len(rows) == 2:
                    break
            if len(rows) != 2:
                raise RuntimeError("Could not collect two steady-state timing trials")
            summaries[kind] = {
                key: (max if key == "peak_gib" else mean)(r[key] for r in rows)
                for key in rows[0]
            }
        results[name] = {"settings": [budget, pages, cap], "setup_seconds": setup, **summaries}
        del scheduler
    return {"parity": parity, "configurations": results}
