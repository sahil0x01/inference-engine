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


def generate(input_ids, max_new_tokens=20, token_times=None):
    return generate_tokens(
        model=model,
        input_ids=input_ids,
        eos_token_id=tokenizer.eos_token_id,
        max_new_tokens=max_new_tokens,
        token_times=token_times,
    )


if __name__ == "__main__":
    prompt = "The capital of France is"

    input_ids = tokenizer(prompt, return_tensors="pt").input_ids

    generated_ids = generate(input_ids, max_new_tokens=30)

    generated_text = tokenizer.decode(generated_ids[0], skip_special_tokens=True)

    print(f"Prompt: {prompt}")
    print(f"Generated: {generated_text}")
    print(f"Tokens generated: {generated_ids.shape[1]}")
