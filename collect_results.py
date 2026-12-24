#!/usr/bin/env python3
"""Collect small, self-contained result artifacts into results/ (HW3).

Creates results/ with metrics JSONs, experiments.csv, error analysis and a
summary/test_stats JSON so the report is verifiable without large outputs/.
Also replaces the boilerplate PEFT README in outputs/final_adapter/ with
model_card.md when present.
"""
import csv
import glob
import json
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
OUT = ROOT / "outputs"
RES = ROOT / "results"


def read_jsonl(path):
    rows = []
    with open(path, encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                rows.append(json.loads(line))
    return rows


def test_stats(pred_path, ref_path):
    ref_ids = [r["id"] for r in read_jsonl(ref_path)]
    rows = read_jsonl(pred_path)
    ids = [r.get("id") for r in rows]
    calls = [r.get("calls") for r in rows]
    nonnull = sum(c is not None for c in calls)
    return {
        "file": str(Path(pred_path).relative_to(ROOT)),
        "rows": len(rows),
        "ref_ids": len(ref_ids),
        "missing_ids": len(set(ref_ids) - set(ids)),
        "extra_ids": len(set(ids) - set(ref_ids)),
        "duplicate_ids": len(ids) - len(set(ids)),
        "parse_share": round(nonnull / len(ref_ids), 4) if ref_ids else 0.0,
        "empty_calls": sum(c == [] for c in calls),
    }


def main():
    RES.mkdir(exist_ok=True)
    for pattern in ["metrics_*.json", "error_analysis.md", "error_analysis.json",
                    "experiments_table.md", "errors_final.jsonl"]:
        for src in sorted(OUT.glob(pattern)):
            shutil.copy2(src, RES / src.name)
    if (ROOT / "experiments.csv").exists():
        shutil.copy2(ROOT / "experiments.csv", RES / "experiments.csv")

    stats = {
        "test_answers_base": test_stats(ROOT / "test_answers_base.jsonl",
                                        ROOT / "data" / "test_inputs.jsonl"),
        "test_answers": test_stats(ROOT / "test_answers.jsonl",
                                   ROOT / "data" / "test_inputs.jsonl"),
    }
    (RES / "test_stats.json").write_text(json.dumps(stats, ensure_ascii=False, indent=2),
                                         encoding="utf-8")

    summary = {"baselines": {}, "variants": [], "final": None, "test_stats": stats}
    for name in ["baseline_zero", "baseline_3shot"]:
        p = OUT / f"metrics_{name}.json"
        if p.exists():
            summary["baselines"][name] = json.loads(p.read_text(encoding="utf-8"))
    if (ROOT / "experiments.csv").exists():
        with open(ROOT / "experiments.csv", newline="", encoding="utf-8") as f:
            summary["variants"] = list(csv.DictReader(f))
    p = OUT / "metrics_final.json"
    if p.exists():
        summary["final"] = json.loads(p.read_text(encoding="utf-8"))
    (RES / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2),
                                      encoding="utf-8")

    card = ROOT / "model_card.md"
    adapter = OUT / "final_adapter"
    if card.exists():
        shutil.copy2(card, RES / "model_card.md")
        if adapter.exists():
            shutil.copy2(card, adapter / "README.md")

    print(f"Collected results into {RES}")


if __name__ == "__main__":
    main()
