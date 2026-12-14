from time import perf_counter

import torch

from model.kv_cache import KVCache


@torch.inference_mode()
def generate(
    model,
    input_ids,
    eos_token_id,
    max_new_tokens=20,
    token_times=None,
    use_cache=False,
):
    if input_ids.size(0) != 1 or not input_ids.size(1) or max_new_tokens < 0:
        raise ValueError("Expected one nonempty prompt and a nonnegative token budget")
    if max_new_tokens == 0:
        return input_ids[:, :0]
    cache = None
    if use_cache:
        cache = KVCache(model, 1, input_ids.size(1) + max_new_tokens - 1)
    prompt_length = input_ids.size(1)
    generated = []

    for _ in range(max_new_tokens):
        if use_cache:
            logits = model(input_ids, last_only=True, cache=cache)[:, -1, :]
        else:
            logits = model(input_ids, last_only=True)[:, -1, :]

        next_token_id = torch.argmax(logits, dim=-1, keepdim=True)

        if use_cache:
            generated.append(next_token_id)
            input_ids = next_token_id
        else:
            input_ids = torch.cat([input_ids, next_token_id], dim=1)

        token_id = next_token_id.item()

        if token_times is not None:
            token_times.append(perf_counter())

        if token_id == eos_token_id:
            break

    return torch.cat(generated, dim=1) if use_cache else input_ids[:, prompt_length:]
