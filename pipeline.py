#!/usr/bin/env python3
"""End-to-end pipeline for HW3 on one or more GPUs.

Schedules independent jobs on separate GPUs, writes logs to outputs/logs/ and
assembles experiments.csv + error analysis at the end.
"""
import argparse
import os
import queue
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent

VARIANTS = [
    ("lora_r8_attention", ["--rank", "8", "--alpha", "16", "--target-modules", "attention"]),
    ("lora_r8_all", ["--rank", "8", "--alpha", "16", "--target-modules", "all"]),
    ("lora_r16_all", ["--rank", "16", "--alpha", "32", "--target-modules", "all"]),
    ("qlora_r16_all", ["--rank", "16", "--alpha", "32", "--target-modules", "all", "--quant", "4bit"]),
    ("lora_r16_all_epochs2", ["--rank", "16", "--alpha", "32", "--target-modules", "all",
                              "--epochs", "2"]),
]


class GpuPool:
    def __init__(self, gpus, python, logs_dir):
        self.gpus = list(gpus)
        self.python = python
        self.logs_dir = Path(logs_dir)
        self.logs_dir.mkdir(parents=True, exist_ok=True)

    def run_parallel(self, tasks, dry_run=False):
        """tasks: list of (name, args list AFTER python). Runs at most len(gpus) at once."""
        if dry_run:
            for name, args in tasks:
                print(f"[dry-run] {name}: {self.python} {' '.join(args)}")
            return
        gpu_queue = queue.Queue()
        for g in self.gpus:
            gpu_queue.put(g)

        def run_one(task):
            name, args = task
            gpu = gpu_queue.get()
            log_path = self.logs_dir / f"{name}.log"
            env = os.environ.copy()
            env["CUDA_VISIBLE_DEVICES"] = str(gpu)
            env.setdefault("TOKENIZERS_PARALLELISM", "false")
            env["PYTHONUNBUFFERED"] = "1"
            t0 = time.time()
            print(f"[start] {name} on GPU {gpu}", flush=True)
            try:
                with open(log_path, "w", encoding="utf-8") as log_f:
                    proc = subprocess.run(
                        [self.python] + args, cwd=str(SCRIPT_DIR), env=env,
                        stdout=log_f, stderr=subprocess.STDOUT,
                    )
                if proc.returncode != 0:
                    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                    raise RuntimeError(f"{name} failed (exit {proc.returncode}); log: {log_path}\n{tail}")
            finally:
                gpu_queue.put(gpu)
            print(f"[done]  {name} on GPU {gpu} in {time.time() - t0:.1f}s", flush=True)

        with ThreadPoolExecutor(max_workers=max(1, len(self.gpus))) as ex:
            futures = [ex.submit(run_one, t) for t in tasks]
            for fut in futures:
                fut.result()

    def run_cpu(self, name, args, dry_run=False):
        if dry_run:
            print(f"[dry-run] {name}: {self.python} {' '.join(args)}")
            return
        log_path = self.logs_dir / f"{name}.log"
        print(f"[run]   {name}", flush=True)
        with open(log_path, "w", encoding="utf-8") as log_f:
            proc = subprocess.run(
                [self.python] + args, cwd=str(SCRIPT_DIR), env=os.environ.copy(),
                stdout=log_f, stderr=subprocess.STDOUT,
            )
        if proc.returncode != 0:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
            raise RuntimeError(f"{name} failed (exit {proc.returncode}); log: {log_path}\n{tail}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--gpus", default=os.environ.get("GPUS", "0"))
    ap.add_argument("--python", default=os.environ.get("PYTHON", sys.executable))
    ap.add_argument("--final-samples", type=int, default=5000)
    ap.add_argument("--variant-samples", type=int, default=400)
    ap.add_argument("--variant-dev-limit", type=int, default=0,
                    help="0 = full dev for variants; positive limits dev slice")
    ap.add_argument("--no-tool-frac", type=float, default=0.2)
    ap.add_argument("--skip-final-train", action="store_true")
    ap.add_argument("--skip-variants", action="store_true")
    ap.add_argument("--skip-prefetch", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()

    if not (SCRIPT_DIR / "data" / "train.jsonl").exists():
        sys.exit(f"Missing {SCRIPT_DIR / 'data' / 'train.jsonl'}. Put the course data in ./data first.")
    gpus = [g.strip() for g in args.gpus.split(",") if g.strip()]
    pool = GpuPool(gpus, args.python, SCRIPT_DIR / "outputs" / "logs")
    (SCRIPT_DIR / "outputs").mkdir(exist_ok=True)

    if not args.skip_prefetch:
        # Prefetch model/tokenizer and compile fla-core once on the first GPU.
        env = os.environ.copy()
        env["CUDA_VISIBLE_DEVICES"] = str(gpus[0])
        env["PYTHONUNBUFFERED"] = "1"
        log_path = SCRIPT_DIR / "outputs" / "logs" / "warmup.log"
        log_path.parent.mkdir(parents=True, exist_ok=True)
        if args.dry_run:
            print(f"[dry-run] warmup: {args.python} warmup.py (GPU {gpus[0]})")
        else:
            print(f"[warmup] loading model and compiling fla-core on GPU {gpus[0]}...", flush=True)
            with open(log_path, "w", encoding="utf-8") as log_f:
                proc = subprocess.run(
                    [args.python, "warmup.py"], cwd=str(SCRIPT_DIR), env=env,
                    stdout=log_f, stderr=subprocess.STDOUT,
                )
            if proc.returncode != 0:
                tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:]
                raise RuntimeError(f"warmup failed; log: {log_path}\n{tail}")

    # Stage 1: baselines and base test predictions in parallel.
    stage1 = [
        ("baseline_zero_dev", [
            "predict.py", "--adapter", "none", "--input", "data/dev.jsonl",
            "--output", "outputs/dev_answers_base_zero.jsonl",
            "--raw-output", "outputs/raw_dev_answers_base_zero.jsonl",
        ]),
        ("baseline_3shot_dev", [
            "predict.py", "--adapter", "none", "--input", "data/dev.jsonl",
            "--output", "outputs/dev_answers_base_3shot.jsonl",
            "--raw-output", "outputs/raw_dev_answers_base_3shot.jsonl",
            "--few-shot", "3", "--few-shot-file", "data/train.jsonl",
        ]),
        ("baseline_test", [
            "predict.py", "--adapter", "none", "--input", "data/test_inputs.jsonl",
            "--output", "test_answers_base.jsonl",
            "--raw-output", "outputs/raw_test_answers_base.jsonl",
        ]),
    ]
    pool.run_parallel(stage1, dry_run=args.dry_run)
    pool.run_cpu("score_baseline_zero", [
        "evaluate_predictions.py", "--pred", "outputs/dev_answers_base_zero.jsonl",
        "--ref", "data/dev.jsonl", "--metrics-out", "outputs/metrics_baseline_zero.json",
    ], dry_run=args.dry_run)
    pool.run_cpu("score_baseline_3shot", [
        "evaluate_predictions.py", "--pred", "outputs/dev_answers_base_3shot.jsonl",
        "--ref", "data/dev.jsonl", "--metrics-out", "outputs/metrics_baseline_3shot.json",
    ], dry_run=args.dry_run)

    # Stage 2: final adapter + 4 comparison variants.
    stage2 = []
    if not args.skip_final_train:
        stage2.append(("train_final", [
            "train.py", "--name", "final", "--max-train-samples", str(args.final_samples),
            "--no-tool-frac", str(args.no_tool_frac),
            "--rank", "16", "--alpha", "32", "--target-modules", "all",
            "--output-dir", "outputs/final_adapter",
            "--metrics-out", "outputs/metrics_final.json",
            "--dev-output", "outputs/dev_answers_final.jsonl",
            "--raw-output", "outputs/raw_dev_answers_final.jsonl",
            "--errors-output", "outputs/errors_final.jsonl",
        ]))
    if not args.skip_variants:
        for name, extra in VARIANTS:
            stage2.append((f"train_{name}", [
                "train.py", "--name", name, "--max-train-samples", str(args.variant_samples),
                "--no-tool-frac", str(args.no_tool_frac),
                "--output-dir", f"outputs/adapters/{name}",
                "--metrics-out", f"outputs/metrics_{name}.json",
                "--dev-output", f"outputs/dev_answers_{name}.jsonl",
                "--raw-output", f"outputs/raw_dev_answers_{name}.jsonl",
                "--eval-dev-limit", str(args.variant_dev_limit),
            ] + extra))
    # Longest job first: final training is the critical path.
    stage2.sort(key=lambda t: 0 if t[0] == "train_final" else 1)
    pool.run_parallel(stage2, dry_run=args.dry_run)

    # Stage 3: final adapter answers on test.
    if not args.skip_final_train:
        pool.run_parallel([("final_test", [
            "predict.py", "--adapter", "outputs/final_adapter",
            "--input", "data/test_inputs.jsonl", "--output", "test_answers.jsonl",
            "--raw-output", "outputs/raw_test_answers.jsonl",
        ])], dry_run=args.dry_run)

    # Stage 4: aggregate experiments and pick error examples.
    pool.run_cpu("build_experiments", ["build_experiments.py"], dry_run=args.dry_run)
    if (SCRIPT_DIR / "outputs" / "errors_final.jsonl").exists() or args.dry_run:
        pool.run_cpu("analyze_errors", ["analyze_errors.py"], dry_run=args.dry_run)
    if (SCRIPT_DIR / "collect_results.py").exists():
        pool.run_cpu("collect_results", ["collect_results.py"], dry_run=args.dry_run)
    print("HW3 pipeline finished.")


if __name__ == "__main__":
    main()
