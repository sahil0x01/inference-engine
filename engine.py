import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from time import perf_counter

MODEL_ID = "Qwen/Qwen3-0.6B"

tokenizer = AutoTokenizer.from_pretrained(MODEL_ID)


model = AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32)

model.eval()


@torch.inference_mode()
def generate(input_ids, max_new_tokens=20, token_times=None):
    prompt_length = input_ids.shape[1]

    for step in range(max_new_tokens):
        outputs = model(input_ids, use_cache=False)

        logits = outputs.logits[:, -1, :]

        next_token_id = torch.argmax(logits, dim=-1, keepdim=True)

        input_ids = torch.cat([input_ids, next_token_id], dim=1)

        token_id = next_token_id.item()

        if token_times is not None:
            token_times.append(perf_counter())

        if token_id == tokenizer.eos_token_id:
            break

    return input_ids[:, prompt_length:]


if __name__ == "__main__":
    prompt = "The capital of France is"

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    generated_ids = generate(input_ids, max_new_tokens=30)

    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    print(f"Prompt: {prompt}")
    print(f"Generated: {generated_text}")
    print(f"Tokens generated: {generated_ids.shape[1]}")
