#!/usr/bin/env python3
"""Prefetch model/tokenizer and compile fla-core kernels once before parallel jobs."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    MODEL_ID, apply_chat_template, build_messages, load_causal_lm, load_tokenizer,
)


def main():
    torch = __import__("torch")
    t0 = time.time()
    tokenizer = load_tokenizer(MODEL_ID)
    model = load_causal_lm(MODEL_ID, dtype=torch.float16)
    if torch.cuda.is_available():
        model.to("cuda")
    model.eval()
    row = {
        "query": "What is the weather in Paris?",
        "tools": [{"name": "get_weather", "description": "Weather lookup",
                   "parameters": {"city": {"type": "str", "description": "City name"}}}],
        "answers": [{"name": "get_weather", "arguments": {"city": "Paris"}}],
    }
    prompt = apply_chat_template(tokenizer, build_messages(row), add_generation_prompt=True)
    inputs = tokenizer(prompt, return_tensors="pt", add_special_tokens=False)
    if torch.cuda.is_available():
        inputs = {k: v.to("cuda") for k, v in inputs.items()}
    with torch.inference_mode():
        out = model.generate(**inputs, max_new_tokens=4, do_sample=False,
                             pad_token_id=tokenizer.pad_token_id)
    text = tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    print(f"warmup ok in {time.time() - t0:.1f}s: {text!r}")


if __name__ == "__main__":
    main()
