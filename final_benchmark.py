import argparse
import asyncio
from dataclasses import dataclass, field
from itertools import accumulate
from json import dumps, loads
from pathlib import Path
from random import Random
from statistics import mean
from time import perf_counter, sleep


@dataclass
class Stream:
    tokens: list[int] = field(default_factory=list)
    times: list[float] = field(default_factory=list)

    def add(self, tokens, timestamp):
        self.tokens.extend(tokens)
        self.times.extend([timestamp] * len(tokens))


def sample_requests(count, input_length, output_length, seed):
    rng = Random(seed)
    input_bounds = (int(0.2 * input_length), int(1.8 * input_length))
    output_bounds = (int(0.2 * output_length), int(1.8 * output_length))
    requests = []
    for _ in range(count):
        length = rng.randint(*input_bounds)
        prompt = [rng.randrange(151643) for _ in range(length)]
        requests.append((prompt, rng.randint(*output_bounds)))
    return requests


def trace(count, quick):
    prompts = sample_requests(count, 512, 128, seed=0)
    prefix_rng = Random(0)
    prefix = [prefix_rng.randrange(151643) for _ in range(384)]
    shared_prompts = [
        (prefix + suffix, limit)
        for suffix, limit in sample_requests(count, 128, 128, seed=1)
    ]

    cases = {}
    for name, rate in [
        ("offline", None), ("online-1", 1), ("online-1.8", 1.8),
        ("online-2", 2), ("online-4", 4), ("online-8", 8),
        ("online-16", 16), ("shared-8", 8),
    ]:
        if quick and name not in ("offline", "online-1.8", "shared-8"):
            continue
        requests = shared_prompts if name == "shared-8" else prompts
        arrival_rng = Random(0)
        offsets = (
            [0.0] * count if rate is None
            else accumulate(arrival_rng.gammavariate(1, 1 / rate) for _ in range(count))
        )
        cases[name] = [(offset, prompt, limit) for offset, (prompt, limit) in zip(offsets, requests)]
    warmup = [
        (0, prompt, limit)
        for prompt, limit in sample_requests(2 if quick else 12, 512, 32, seed=1)
    ]
    return {"cases": cases, "warmup": warmup}


def percentile(values, fraction):
    ordered = sorted(values)
    index = fraction * (len(ordered) - 1)
    lower = int(index)
    weight = index - lower
    upper = min(lower + 1, len(ordered) - 1)
    return ordered[lower] * (1 - weight) + ordered[upper] * weight


def report(jobs, streams, seconds, eos):
    ttft, tpot, itl, e2e = [], [], [], []
    stopped = 0
    lengths = []
    for (offset, _, limit), stream in zip(jobs, streams, strict=True):
        tokens, times = stream.tokens, stream.times
        if not tokens or len(tokens) > limit or any(token in eos for token in tokens[:-1]):
            raise RuntimeError(f"Invalid completion of {len(tokens)} tokens with limit {limit}")
        if len(tokens) < limit and tokens[-1] not in eos:
            raise RuntimeError(f"Completion ended early without EOS ({len(tokens)}/{limit})")
        stopped += tokens[-1] in eos
        lengths.append(len(tokens))
        ttft.append(times[0] - offset)
        e2e.append(times[-1] - offset)
        if len(times) > 1:
            tpot.append((times[-1] - times[0]) / (len(times) - 1))
            itl.extend(b - a for a, b in zip(times, times[1:]))

    return {
        "requests": len(jobs),
        "output_tokens": sum(lengths),
        "mean_output_tokens": mean(lengths),
        "eos_completions": stopped,
        "seconds": seconds,
        "output_tok_s": sum(lengths) / seconds,
        **{
            f"{name}_ms": {
                f"p{int(p * 100)}": percentile(values, p) * 1000 if values else None
                for p in (0.50, 0.90, 0.99)
            }
            for name, values in (("ttft", ttft), ("tpot", tpot), ("itl", itl), ("e2e", e2e))
        },
    }


def custom_backend(weights, eos, shared):
    import torch

    from model.qwen import Qwen3
    from overlap_batch import OverlapBatcher

    model = Qwen3.load(Path(weights), device="cuda", dtype=torch.bfloat16).eval()
    model.configure_packed_compile()
    engine = OverlapBatcher(
        model, 128, 0, eos, capacity=4096, token_budget=2048,
        num_pages=4096, prefix_cache=shared,
    )
    engine.enable_cuda_decode((1, 2, 4, 8, 16, 32, 48, 64, 96, 128))

    def busy():
        return engine.active or engine.waiting or engine.pending is not None

    def run(jobs):
        first_request = engine.next_id
        if shared:
            engine.cache.prefix_index.clear()
        streams = [Stream() for _ in jobs]
        torch.cuda.synchronize()
        start = perf_counter()
        sent = 0
        while sent < len(jobs) or busy():
            now = perf_counter() - start
            while sent < len(jobs) and jobs[sent][0] <= now:
                _, prompt, limit = jobs[sent]
                engine.submit(prompt, limit)
                sent += 1
            if busy():
                events = engine.step()
                timestamp = perf_counter() - start
                for event in events:
                    streams[event.request_id - first_request].add((event.token_id,), timestamp)
            elif sent < len(jobs):
                sleep(max(0, jobs[sent][0] - (perf_counter() - start)))
        return report(jobs, streams, perf_counter() - start, eos)

    return run


async def run_baseline(name, weights, eos, shared, warmup, cases):
    if name == "vllm":
        from vllm import AsyncEngineArgs, AsyncLLMEngine, SamplingParams
        from vllm.sampling_params import RequestOutputKind

        engine = AsyncLLMEngine.from_engine_args(AsyncEngineArgs(
            model=weights, dtype="bfloat16", max_model_len=4096, generation_config="vllm",
            enable_prefix_caching=shared, skip_tokenizer_init=True, disable_log_stats=True,
        ))

        async def generate(prompt, limit, stream, start, request_id):
            params = SamplingParams(
                temperature=0, max_tokens=limit, stop_token_ids=eos,
                detokenize=False, output_kind=RequestOutputKind.DELTA,
            )
            async for event in engine.generate({"prompt_token_ids": prompt}, params, request_id):
                stream.add(event.outputs[0].token_ids, perf_counter() - start)

    else:
        from sglang import Engine

        engine = Engine(
            model_path=weights, dtype="bfloat16", context_length=4096,
            disable_radix_cache=not shared, skip_tokenizer_init=True,
            cuda_graph_config={"decode": {"max_bs": 128}},
            incremental_streaming_output=True, log_level="warning",
        )

        async def generate(prompt, limit, stream, start, request_id):
            events = await engine.async_generate(
                input_ids=prompt, rid=request_id, stream=True,
                sampling_params={
                    "temperature": 0, "max_new_tokens": limit, "stop_token_ids": eos,
                    "no_stop_trim": True, "stream_interval": 1,
                },
            )
            async for event in events:
                stream.add(event["output_ids"], perf_counter() - start)

    async def run(jobs, case):
        streams = [Stream() for _ in jobs]
        start = perf_counter()

        async def request(index, job):
            offset, prompt, limit = job
            await asyncio.sleep(max(0, offset - (perf_counter() - start)))
            await generate(prompt, limit, streams[index], start, f"{case}-{index}")

        await asyncio.gather(*(request(index, job) for index, job in enumerate(jobs)))
        return report(jobs, streams, perf_counter() - start, eos)

    results = {}
    try:
        await run(warmup, "warmup")
        for name, jobs in cases.items():
            results[name] = await run(jobs, name)
            print(name, dumps(results[name]), flush=True)
    finally:
        engine.shutdown()
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("engine", choices=("trace", "ours", "vllm", "sglang"))
    parser.add_argument("output", type=Path)
    parser.add_argument("--trace", type=Path)
    parser.add_argument("--weights")
    parser.add_argument("--shared", action="store_true")
    parser.add_argument("--quick", action="store_true")
    args = parser.parse_args()
    if args.engine == "trace":
        args.output.write_text(dumps(trace(8 if args.quick else 100, args.quick)))
        return

    workload = loads(args.trace.read_text())
    stop = loads((Path(args.weights) / "generation_config.json").read_text())["eos_token_id"]
    eos = [stop] if isinstance(stop, int) else stop
    cases = {
        name: jobs for name, jobs in workload["cases"].items()
        if name.startswith("shared-") == args.shared
    }
    if args.engine == "ours":
        import torch

        with torch.inference_mode():
            run = custom_backend(args.weights, eos, args.shared)
            run(workload["warmup"])
            results = {}
            for name, jobs in cases.items():
                results[name] = run(jobs)
                print(name, dumps(results[name]), flush=True)
    else:
        results = asyncio.run(run_baseline(args.engine, args.weights, eos, args.shared, workload["warmup"], cases))
    args.output.write_text(dumps(results))


if __name__ == "__main__":
    main()
