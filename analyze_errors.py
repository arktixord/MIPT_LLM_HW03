#!/usr/bin/env python3
"""Select 5 diverse HW3 dev errors and print a compact table for the report."""
import argparse
import collections
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from common import read_jsonl, write_json  # noqa: E402


def short(obj, limit=450):
    s = json.dumps(obj, ensure_ascii=False) if not isinstance(obj, str) else obj
    s = s.replace("\n", " ")
    return s if len(s) <= limit else s[:limit] + "..."


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--errors", default="outputs/errors_final.jsonl")
    ap.add_argument("--out-md", default="outputs/error_analysis.md")
    ap.add_argument("--out-json", default="outputs/error_analysis.json")
    args = ap.parse_args()

    errors = read_jsonl(args.errors)
    counts = collections.Counter(e["reason"] for e in errors)
    print("Error reasons:", dict(counts))

    # Prefer one example per distinct reason, then fill up to 5.
    selected = []
    used = set()
    by_reason = collections.defaultdict(list)
    for e in errors:
        by_reason[e["reason"]].append(e)
    for reason in counts:
        if len(selected) < 5 and by_reason[reason]:
            e = by_reason[reason][0]
            selected.append(e)
            used.add(e["id"])
    for e in errors:
        if len(selected) >= 5:
            break
        if e["id"] not in used:
            selected.append(e)
            used.add(e["id"])
    selected = selected[:5]

    lines = [
        "| # | id | reason | query (short) | expected | got | raw (short) |",
        "| --- | --- | --- | --- | --- | --- | --- |",
    ]
    for i, e in enumerate(selected, 1):
        lines.append(
            f"| {i} | {e['id']} | {e['reason']} | {short(e['query'], 220)} | "
            f"{short(e['expected'], 220)} | {short(e['got'], 220)} | "
            f"{short(e.get('raw', ''), 220)} |"
        )
    text = "\n".join(lines)
    with open(args.out_md, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    write_json(args.out_json, {
        "total_errors": len(errors),
        "reason_counts": dict(counts),
        "selected": selected,
    })
    print(text)
    print(f"\nSaved {args.out_md} and {args.out_json}")


if __name__ == "__main__":
    main()
