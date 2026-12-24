#!/usr/bin/env python3
"""Predict tool calls for HW3.

Example:
    python predict.py --adapter outputs/final_adapter --input data/test_inputs.jsonl --output test_answers.jsonl
    python predict.py --adapter none --input data/test_inputs.jsonl --output test_answers_base.jsonl
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    MAX_NEW_TOKENS, MODEL_ID, load_inference_model, predict_rows, read_jsonl,
    select_few_shot, write_jsonl,
)


def main():
    ap = argparse.ArgumentParser(description="HW3 tool-calling prediction")
    ap.add_argument("--adapter", default="none", help="PEFT adapter path or id, or 'none' for base model")
    ap.add_argument("--input", default="data/test_inputs.jsonl")
    ap.add_argument("--output", default="test_answers.jsonl")
    ap.add_argument("--raw-output", default=None,
                    help="optional JSONL path to save id, calls and raw generated text")
    ap.add_argument("--batch-size", type=int, default=16)
    ap.add_argument("--max-new-tokens", type=int, default=MAX_NEW_TOKENS)
    ap.add_argument("--max-prompt-length", type=int, default=2048)
    ap.add_argument("--dtype", default="float16", choices=["float16", "bfloat16", "float32"])
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--few-shot", type=int, default=0, help="number of few-shot examples from --few-shot-file")
    ap.add_argument("--few-shot-file", default="data/train.jsonl")
    ap.add_argument("--shard-index", type=int, default=0)
    ap.add_argument("--shard-count", type=int, default=1)
    args = ap.parse_args()

    rows = read_jsonl(args.input)
    if args.shard_count > 1:
        rows = rows[args.shard_index::args.shard_count]
    few_shot_rows = []
    if args.few_shot > 0:
        few_shot_rows = select_few_shot(read_jsonl(args.few_shot_file), args.few_shot)

    model, tokenizer, device = load_inference_model(args.adapter, args.model_id, args.dtype)
    preds = predict_rows(
        model, tokenizer, rows,
        batch_size=args.batch_size,
        max_new_tokens=args.max_new_tokens,
        few_shot_rows=few_shot_rows,
        device=device,
        max_prompt_length=args.max_prompt_length,
    )
    out_rows = [{"id": p["id"], "calls": p["calls"]} for p in preds]
    write_jsonl(args.output, out_rows)
    if args.raw_output:
        write_jsonl(args.raw_output, [
            {"id": p["id"], "calls": p["calls"], "raw": p.get("_raw")} for p in preds
        ])
    print(f"Wrote {len(out_rows)} predictions to {args.output}")


if __name__ == "__main__":
    main()
