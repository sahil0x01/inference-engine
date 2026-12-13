from time import perf_counter
from statistics import mean

from engine import generate, tokenizer


PROMPT = "The capital of France is"
MAX_NEW_TOKENS = 30
WARMUP_RUNS = 2
BENCHMARK_RUNS = 5


def benchmark_once(input_ids):
    token_times = []

    start = perf_counter()

    generated_ids = generate(
        input_ids, max_new_tokens=MAX_NEW_TOKENS, token_times=token_times
    )

    num_tokens = generated_ids.shape[1]

    assert len(token_times) == num_tokens

    if num_tokens < 2:
        raise ValueError("Need at least two tokens to measure TPOT")

    ttft = token_times[0] - start

    e2e = token_times[-1] - start

    tpot = (e2e - ttft) / (num_tokens - 1)

    throughput = num_tokens / e2e

    return {
        "ttft": ttft * 1000,
        "tpot": tpot * 1000,
        "e2e": e2e * 1000,
        "throughput": throughput,
        "num_tokens": num_tokens,
    }


def main():
    input_ids = tokenizer(PROMPT, return_tensors="pt").input_ids

    print(f"Input tokens: {input_ids.shape[1]}")
    print(f"Max output tokens: {MAX_NEW_TOKENS}")

    print("\nWarming up...")

    for i in range(WARMUP_RUNS):
        generate(input_ids, max_new_tokens=MAX_NEW_TOKENS)

        print(f"Warmup {i + 1}/{WARMUP_RUNS} complete")

    print("\nRunning benchmarks...")

    results = []

    for i in range(BENCHMARK_RUNS):
        result = benchmark_once(input_ids)

        results.append(result)

        print(
            f"Run {i + 1} | "
            f"TTFT: {result['ttft']:.2f} ms | "
            f"TPOT: {result['tpot']:.2f} ms | "
            f"E2E: {result['e2e']:.2f} ms | "
            f"TPS: {result['throughput']:.2f} | "
            f"Tokens: {result['num_tokens']}"
        )
    avg_ttft = mean(r["ttft"] for r in results)
    avg_tpot = mean(r["tpot"] for r in results)
    avg_e2e = mean(r["e2e"] for r in results)
    avg_tps = mean(r["throughput"] for r in results)

    print("\n===== Benchmark Results =====")

    print(f"Average TTFT: {avg_ttft:.2f} ms")
    print(f"Average TPOT: {avg_tpot:.2f} ms")
    print(f"Average E2E:  {avg_e2e:.2f} ms")
    print(f"Average TPS:  {avg_tps:.2f} tokens/sec")


if __name__ == "__main__":
    main()
