#!/usr/bin/env python3
"""Train a LoRA / QLoRA / DoRA adapter for HW3 and optionally evaluate on dev.

Example (final adapter):
    python train.py --name final --max-train-samples 5000 --rank 16 --target-modules all \
        --output-dir outputs/final_adapter --dev-output outputs/dev_answers_final.jsonl
"""
import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from common import (  # noqa: E402
    MAX_NEW_TOKENS, MODEL_ID, build_config, build_messages, build_no_tool_rows,
    encode_chat_example, get_target_modules, gold_answer_text, load_causal_lm,
    load_tokenizer, predict_rows, read_jsonl, write_json, write_jsonl,
)
import score as score_lib  # noqa: E402


def parse_args():
    ap = argparse.ArgumentParser(description="HW3 LoRA/QLoRA/DoRA trainer")
    ap.add_argument("--name", default="final")
    ap.add_argument("--model-id", default=MODEL_ID)
    ap.add_argument("--train-file", default="data/train.jsonl")
    ap.add_argument("--dev-file", default="data/dev.jsonl")
    ap.add_argument("--max-train-samples", type=int, default=5000, help="0 = all train rows")
    ap.add_argument("--no-tool-frac", type=float, default=0.2,
                    help="fraction of final training set synthesized as no-tool rows (0 = off)")
    ap.add_argument("--synthetic-seed", type=int, default=None,
                    help="seed for synthetic no-tool sampling (default: seed + 1000)")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--rank", type=int, default=16)
    ap.add_argument("--alpha", type=int, default=32)
    ap.add_argument("--dropout", type=float, default=0.05)
    ap.add_argument("--target-modules", default="all", help="'attention', 'all', or comma list")
    ap.add_argument("--use-dora", action="store_true")
    ap.add_argument("--quant", choices=["none", "4bit"], default="none")
    ap.add_argument("--epochs", type=float, default=1.0)
    ap.add_argument("--max-steps", type=int, default=-1)
    ap.add_argument("--warmup-steps", type=int, default=-1,
                    help="LR warmup steps (-1 = 3%% of estimated optimizer steps)")
    ap.add_argument("--batch-size", type=int, default=4)
    ap.add_argument("--grad-accum", type=int, default=4)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--max-length", type=int, default=1536)
    ap.add_argument("--train-sampling-strategy", default="group_by_length",
                    choices=["group_by_length", "random", "sequential"])
    ap.add_argument("--gradient-checkpointing", action=argparse.BooleanOptionalAction,
                    default=True, help="enable activation/gradient checkpointing")
    ap.add_argument("--output-dir", default=None)
    ap.add_argument("--metrics-out", default=None)
    ap.add_argument("--dev-output", default=None)
    ap.add_argument("--raw-output", default=None, help="optional JSONL with raw dev generations")
    ap.add_argument("--errors-output", default=None)
    ap.add_argument("--eval-dev-limit", type=int, default=0, help="0 = full dev")
    ap.add_argument("--eval-batch-size", type=int, default=16)
    ap.add_argument("--skip-eval", action="store_true")
    ap.add_argument("--dtype", default="float16", choices=["float32", "float16"])
    ap.add_argument("--fp16", action=argparse.BooleanOptionalAction, default=False,
                    help="use AMP fp16 in Trainer when CUDA is available")
    return ap.parse_args()


def select_train_rows(rows, n, seed):
    if n <= 0 or n >= len(rows):
        out = list(rows)
    else:
        out = random.Random(seed).sample(rows, n)
    return out


def main():
    args = parse_args()
    torch = __import__("torch")

    output_dir = args.output_dir or f"outputs/{args.name}_adapter"
    metrics_out = args.metrics_out or f"outputs/metrics_{args.name}.json"
    dev_output = args.dev_output or f"outputs/dev_answers_{args.name}.jsonl"
    Path(output_dir).mkdir(parents=True, exist_ok=True)
    Path(metrics_out).parent.mkdir(parents=True, exist_ok=True)

    real_train_rows = select_train_rows(read_jsonl(args.train_file), args.max_train_samples, args.seed)
    frac = max(0.0, min(0.5, args.no_tool_frac))
    n_synth = int(round(len(real_train_rows) * frac / (1.0 - frac))) if frac > 0 else 0
    synth_seed = args.synthetic_seed if args.synthetic_seed is not None else args.seed + 1000
    synth_rows = build_no_tool_rows(real_train_rows, n_synth, synth_seed)
    train_rows = real_train_rows + synth_rows
    print(f"[{args.name}] train rows: {len(real_train_rows)} real + {len(synth_rows)} synthetic no-tool "
          f"= {len(train_rows)} (target no-tool frac {frac})")
    dev_rows = read_jsonl(args.dev_file)
    if args.eval_dev_limit > 0:
        dev_rows = dev_rows[:args.eval_dev_limit]

    tokenizer = load_tokenizer(args.model_id)
    tokenizer.padding_side = "right"
    targets = get_target_modules(args.target_modules)

    if args.quant == "4bit":
        from transformers import BitsAndBytesConfig
        from peft import prepare_model_for_kbit_training
        bnb_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.float16,
            bnb_4bit_use_double_quant=True,
        )
        model = load_causal_lm(
            args.model_id, dtype=torch.float32,
            quantization_config=bnb_config, device_map={"": 0},
        )
        model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=False)
        device_label = "cuda"
    else:
        dtype = torch.float16 if args.dtype == "float16" else torch.float32
        model = load_causal_lm(args.model_id, dtype=dtype)
        if torch.cuda.is_available():
            model.to("cuda")
        device_label = "cuda" if torch.cuda.is_available() else "cpu"

    from peft import LoraConfig, get_peft_model
    lora_config = LoraConfig(
        r=args.rank,
        lora_alpha=args.alpha,
        lora_dropout=args.dropout,
        bias="none",
        task_type="CAUSAL_LM",
        target_modules=targets,
        use_dora=args.use_dora,
    )
    model = get_peft_model(model, lora_config)
    trainable_params = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[{args.name}] trainable params: {trainable_params:,} / {total_params:,}")

    # Pre-tokenize the training examples with loss only on the assistant answer.
    examples = []
    for row in train_rows:
        messages = build_messages(row)
        messages.append({"role": "assistant", "content": gold_answer_text(row)})
        examples.append(encode_chat_example(tokenizer, messages, max_length=args.max_length))
    print(f"[{args.name}] prepared {len(examples)} training examples from {len(train_rows)} rows")

    from torch.utils.data import Dataset

    class ListDataset(Dataset):
        def __init__(self, items):
            self.items = items

        def __len__(self):
            return len(self.items)

        def __getitem__(self, idx):
            return self.items[idx]

    pad_id = tokenizer.pad_token_id

    def collator(features):
        max_len = max(len(f["input_ids"]) for f in features)
        input_ids, attention_mask, labels = [], [], []
        for f in features:
            pad = max_len - len(f["input_ids"])
            input_ids.append(f["input_ids"] + [pad_id] * pad)
            attention_mask.append(f["attention_mask"] + [0] * pad)
            labels.append(f["labels"] + [-100] * pad)
        return {
            "input_ids": torch.tensor(input_ids, dtype=torch.long),
            "attention_mask": torch.tensor(attention_mask, dtype=torch.long),
            "labels": torch.tensor(labels, dtype=torch.long),
        }

    from transformers import Trainer, TrainingArguments
    steps_per_epoch = max(1, math.ceil(len(examples) / max(1, args.batch_size * args.grad_accum)))
    total_steps_est = max(1, int(round(steps_per_epoch * args.epochs)))
    warmup_steps = args.warmup_steps if args.warmup_steps >= 0 else int(round(0.03 * total_steps_est))
    ta_kwargs = dict(
        output_dir=str(Path(output_dir) / "trainer_tmp"),
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=warmup_steps,
        weight_decay=0.0,
        logging_steps=5,
        logging_first_step=True,
        save_strategy="no",
        report_to="none",
        fp16=bool(torch.cuda.is_available() and args.fp16),
        bf16=False,
        optim="adamw_torch",
        max_grad_norm=1.0,
        remove_unused_columns=False,
        dataloader_pin_memory=False,
        dataloader_num_workers=0,
        seed=args.seed,
        data_seed=args.seed,
        train_sampling_strategy=args.train_sampling_strategy,
        activation_checkpointing=args.gradient_checkpointing,
    )
    training_args = build_config(TrainingArguments, **ta_kwargs)
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ListDataset(examples),
        data_collator=collator,
    )

    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()
    t0 = time.time()
    trainer.train()
    train_minutes = (time.time() - t0) / 60.0
    peak_memory_gb = (
        torch.cuda.max_memory_allocated() / (1024 ** 3) if torch.cuda.is_available() else 0.0
    )
    print(f"[{args.name}] training done in {train_minutes:.2f} min, peak {peak_memory_gb:.2f} GB")

    model.save_pretrained(output_dir)
    metrics = {
        "name": args.name,
        "model_id": args.model_id,
        "train_examples": len(train_rows),
        "train_real_examples": len(real_train_rows),
        "synthetic_no_tool_examples": len(synth_rows),
        "no_tool_frac": frac,
        "rank": args.rank,
        "alpha": args.alpha,
        "dropout": args.dropout,
        "target_modules_name": args.target_modules,
        "target_modules": targets,
        "use_dora": args.use_dora,
        "quant": args.quant,
        "epochs": args.epochs,
        "max_steps": args.max_steps,
        "train_steps": int(getattr(trainer.state, "global_step", 0)),
        "batch_size": args.batch_size,
        "grad_accum": args.grad_accum,
        "learning_rate": args.lr,
        "warmup_steps": warmup_steps,
        "max_length": args.max_length,
        "train_sampling_strategy": args.train_sampling_strategy,
        "activation_checkpointing": bool(args.gradient_checkpointing),
        "fp16_amp": bool(args.fp16),
        "eval_max_new_tokens": MAX_NEW_TOKENS,
        "trainable_params": trainable_params,
        "total_params": total_params,
        "train_minutes": round(train_minutes, 4),
        "peak_memory_gb": round(peak_memory_gb, 4),
        "adapter_dir": output_dir,
        "world": device_label,
    }

    if not args.skip_eval:
        try:
            model.config.use_cache = True
        except Exception:
            pass
        model.eval()
        preds = predict_rows(
            model, tokenizer, dev_rows,
            batch_size=args.eval_batch_size,
            max_new_tokens=MAX_NEW_TOKENS,
            device=torch.device("cuda" if torch.cuda.is_available() else "cpu"),
        )
        write_jsonl(dev_output, [{"id": p["id"], "calls": p["calls"]} for p in preds])
        raw_by_id = {p["id"]: p.get("_raw") for p in preds}
        if args.raw_output:
            write_jsonl(args.raw_output, [
                {"id": p["id"], "calls": p["calls"], "raw": p.get("_raw")} for p in preds
            ])
        ref_by_id = {r["id"]: r for r in dev_rows}
        pred_rows = read_jsonl(dev_output)
        res = score_lib.score(pred_rows, dev_rows)
        metrics["dev_eval_examples"] = len(dev_rows)
        metrics["dev_accuracy"] = round(res["accuracy"], 6)
        metrics["dev_name_accuracy"] = round(res["name_accuracy"], 6)
        metrics["dev_valid_share"] = round(res["valid_share"], 6)
        metrics["dev_by_group"] = {
            k: {"accuracy": round(v[0], 6), "n": v[1]} for k, v in res["by_group"].items()
        }
        if args.errors_output:
            pred_by_id = {}
            for r in pred_rows:
                pred_by_id.setdefault(r.get("id"), r)
            errors = []
            for d in res["details"]:
                if d["correct"]:
                    continue
                ref = ref_by_id[d["id"]]
                errors.append({
                    "id": d["id"],
                    "reason": d["reason"],
                    "query": ref["query"],
                    "tools": ref["tools"],
                    "expected": ref["answers"],
                    "got": (pred_by_id.get(d["id"]) or {}).get("calls"),
                    "raw": raw_by_id.get(d["id"]),
                })
            write_jsonl(args.errors_output, errors)
        print(f"[{args.name}] dev accuracy: {res['accuracy']:.4f} (n={len(dev_rows)})")

    write_json(metrics_out, metrics)
    print(f"[{args.name}] metrics saved to {metrics_out}, adapter in {output_dir}")


if __name__ == "__main__":
    main()
