from time import perf_counter

import torch


@torch.inference_mode()
def generate(
    model,
    input_ids,
    eos_token_id,
    max_new_tokens=20,
    token_times=None,
):
    prompt_length = input_ids.shape[1]

    for _ in range(max_new_tokens):
        logits = model(input_ids, last_only=True)[:, -1, :]

        next_token_id = torch.argmax(logits, dim=-1, keepdim=True)

        input_ids = torch.cat([input_ids, next_token_id], dim=1)

        token_id = next_token_id.item()

        if token_times is not None:
            token_times.append(perf_counter())

        if token_id == eos_token_id:
            break

    return input_ids[:, prompt_length:]
