#!/usr/bin/env python3
"""Build experiments.csv from training metrics JSON files (HW3)."""
import argparse
import csv
import glob
import json
import os
from pathlib import Path


def read_metrics(path):
    with open(path, encoding="utf-8") as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--outputs-dir", default="outputs")
    ap.add_argument("--out-csv", default="experiments.csv")
    ap.add_argument("--out-stats", default="outputs/report_stats.json")
    ap.add_argument("--variants", default="lora_r8_attention,lora_r8_all,lora_r16_all,qlora_r16_all,lora_r16_all_epochs2")
    args = ap.parse_args()

    variant_names = [v.strip() for v in args.variants.split(",") if v.strip()]
    rows = []
    stats = {"baselines": {}, "variants": {}, "final": None}
    for name in variant_names:
        path = Path(args.outputs_dir) / f"metrics_{name}.json"
        if not path.exists():
            print(f"WARNING: missing {path}")
            continue
        m = read_metrics(path)
        if "dev_accuracy" not in m:
            print(f"WARNING: {name} has no dev_accuracy")
            continue
        rows.append({
            "name": name,
            "trainable_params": int(m["trainable_params"]),
            "train_minutes": round(float(m["train_minutes"]), 2),
            "peak_memory_gb": round(float(m["peak_memory_gb"]), 2),
            "dev_accuracy": round(float(m["dev_accuracy"]), 4),
        })
        stats["variants"][name] = m

    with open(args.out_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f, fieldnames=["name", "trainable_params", "train_minutes", "peak_memory_gb", "dev_accuracy"]
        )
        writer.writeheader()
        for r in rows:
            writer.writerow(r)
    print(f"Wrote {len(rows)} rows to {args.out_csv}")

    out_dir = Path(args.outputs_dir)
    for key, fname in [("baseline_zero", "metrics_baseline_zero.json"),
                       ("baseline_3shot", "metrics_baseline_3shot.json"),
                       ("final", "metrics_final.json")]:
        p = out_dir / fname
        if p.exists():
            val = read_metrics(p)
            if key == "final":
                stats["final"] = val
            else:
                stats["baselines"][key] = val

    Path(args.out_stats).parent.mkdir(parents=True, exist_ok=True)
    with open(args.out_stats, "w", encoding="utf-8") as f:
        json.dump(stats, f, ensure_ascii=False, indent=2)
    print(f"Wrote stats to {args.out_stats}")

    # Markdown helper for the report.
    lines = [
        "| variant | trainable_params | train_minutes | peak_memory_gb | dev_accuracy |",
        "| --- | ---: | ---: | ---: | ---: |",
    ]
    for r in rows:
        lines.append(
            f"| {r['name']} | {r['trainable_params']:,} | {r['train_minutes']:.1f} | "
            f"{r['peak_memory_gb']:.2f} | {r['dev_accuracy']:.4f} |"
        )
    table_path = out_dir / "experiments_table.md"
    table_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"Wrote {table_path}")


if __name__ == "__main__":
    main()
