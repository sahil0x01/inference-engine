import pytest
import torch

from transformers import AutoModelForCausalLM, GenerationConfig

from engine import MODEL_ID, generate, model, tokenizer


@pytest.fixture(scope="module")
def reference():
    return AutoModelForCausalLM.from_pretrained(MODEL_ID, dtype=torch.float32).eval()


@torch.inference_mode()
def test_logits(reference):
    ids = tokenizer("The capital of France is", return_tensors="pt").input_ids
    ids = torch.cat((ids, ids.flip(1)), dim=0)
    expected = reference(ids, use_cache=False).logits
    actual = model(ids)
    torch.testing.assert_close(actual, expected, atol=1e-4, rtol=1e-4)
    torch.testing.assert_close(model(ids, last_only=True), expected[:, -1:], atol=1e-4, rtol=1e-4)


def test_weight_tying():
    assert model.lm_head.weight is model.embed_tokens.weight


@torch.inference_mode()
def reference_generate(reference, input_ids, max_new_tokens):
    config = GenerationConfig(
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=False,
        eos_token_id=tokenizer.eos_token_id,
        pad_token_id=tokenizer.pad_token_id,
    )

    output_ids = reference.generate(
        input_ids=input_ids,
        attention_mask=torch.ones_like(input_ids),
        generation_config=config,
        use_model_defaults=False,
    )

    prompt_length = input_ids.shape[1]

    return output_ids[:, prompt_length:]


@pytest.mark.parametrize(
    "prompt, max_new_tokens",
    [
        ("The capital of France is", 10),
        ("What is 2 + 2?", 10),
        ("def fibonacci(n):", 20),
        ("Once upon a time", 30),
        ("Hello", 5),
    ],
    ids=["geography", "mathematics", "programming", "story", "short_prompt"],
)
def test_greedy_generation(reference, prompt, max_new_tokens):
    input_ids = tokenizer(prompt, return_tensors="pt").input_ids
    expected = reference_generate(reference, input_ids, max_new_tokens)
    actual = generate(input_ids, max_new_tokens)

    assert actual.shape == expected.shape
    differences = (actual != expected).nonzero()
    if differences.numel():
        position = differences[0, 1].item()
        pytest.fail(
            f"First mismatch at generated token {position + 1} for {prompt!r}: "
            f"expected ID {expected[0, position].item()}, "
            f"got {actual[0, position].item()}"
        )


def test_single_token(reference):
    input_ids = tokenizer("Hello", return_tensors="pt").input_ids
    actual = generate(input_ids, max_new_tokens=1)
    assert actual.shape == (1, 1)
    assert torch.equal(actual, reference_generate(reference, input_ids, 1))


def test_zero_tokens():
    input_ids = tokenizer("Hello", return_tensors="pt").input_ids
    actual = generate(input_ids, max_new_tokens=0)
    assert actual.shape == (1, 0)


def test_eos_stopping(monkeypatch):
    eos = tokenizer.eos_token_id

    def predict_eos(input_ids, last_only):
        logits = torch.zeros(1, 1, model.config.vocab_size)
        logits[0, 0, eos] = 1
        return logits

    monkeypatch.setattr(model, "forward", predict_eos)
    input_ids = tokenizer("Hello", return_tensors="pt").input_ids
    actual = generate(input_ids, max_new_tokens=5)
    assert actual.tolist() == [[eos]]
