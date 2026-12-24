#!/usr/bin/env python3
"""Evaluate a HW3 prediction file against dev.jsonl using the official score.py functions."""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score as score_lib  # noqa: E402
from common import read_jsonl, write_json, write_jsonl  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pred", required=True)
    ap.add_argument("--ref", default="data/dev.jsonl")
    ap.add_argument("--metrics-out", required=True)
    ap.add_argument("--errors-out", default=None)
    args = ap.parse_args()

    pred_rows = read_jsonl(args.pred)
    ref_rows = read_jsonl(args.ref)
    res = score_lib.score(pred_rows, ref_rows)
    summary = {
        "n": res["n"],
        "accuracy": round(res["accuracy"], 6),
        "name_accuracy": round(res["name_accuracy"], 6),
        "valid_share": round(res["valid_share"], 6),
        "missing": res["missing"],
        "duplicates": res["duplicates"],
        "extra_ids": res["extra_ids"],
        "by_group": {k: {"accuracy": round(v[0], 6), "n": v[1]} for k, v in res["by_group"].items()},
    }
    write_json(args.metrics_out, summary)
    print(f"{args.pred}: accuracy={res['accuracy']:.4f}, name_accuracy={res['name_accuracy']:.4f}, "
          f"valid_share={res['valid_share']:.4f}, n={res['n']}")

    if args.errors_out:
        ref_by_id = {r["id"]: r for r in ref_rows}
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
            })
        write_jsonl(args.errors_out, errors)
        print(f"errors: {len(errors)} -> {args.errors_out}")


if __name__ == "__main__":
    main()
