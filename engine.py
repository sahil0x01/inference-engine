from huggingface_hub import snapshot_download
from transformers import AutoTokenizer

from model.qwen import Qwen3
from generation import generate as generate_tokens

MODEL_ID = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)

checkpoint = snapshot_download(
    MODEL_ID, allow_patterns=["config.json", "model.safetensors"]
)

model = Qwen3.load(checkpoint)


def generate(input_ids, max_new_tokens=20, token_times=None, *, use_cache=False):
    return generate_tokens(
        model=model,
        input_ids=input_ids,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_new_tokens,
        token_times=token_times,
        use_cache=use_cache,
    )


def demo_static(use_cache):
    from static_batch import StaticBatcher

    scheduler = StaticBatcher(
        model, 2, tokenizer.pad_token_id, tokenizer.eos_token_id, use_cache=use_cache
    )
    requests = [
        scheduler.submit(tokenizer.encode(text), budget)
        for text, budget in [
            ("The capital of France is", 2),
            ("Once upon a time", 5),
            ("The capital of Italy is", 2),
        ]
    ]
    while scheduler.active or scheduler.waiting:
        events = scheduler.step()
        print(" | ".join(
            f"#{e.request_id} {tokenizer.decode([e.token_id])!r} {e.finish_reason or ''}"
            for e in events
        ))
    for request in requests:
        text = tokenizer.decode([*request.prompt, *request.output], skip_special_tokens=True)
        print(f"#{request.request_id} {text}")


def demo_single(use_cache):
    prompt = "The capital of France is"

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    generated_ids = generate(input_ids, max_new_tokens=30, use_cache=use_cache)

    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    print(f"Prompt: {prompt}")
    print(f"Generated: {generated_text}")
    print(f"Tokens generated: {generated_ids.shape[1]}")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--static", action="store_true")
    parser.add_argument("--cache", action="store_true")
    args = parser.parse_args()
    if args.static:
        demo_static(args.cache)
    else:
        demo_single(args.cache)
