#!/usr/bin/env python3
"""Print a human-readable correction analysis report from corrections.jsonl.

Reads the append-only corrections log produced by build_corrections.py and
summarises correction rates, error type breakdown, most common label swaps,
and the most frequent tokens introduced by human correction.

Usage:
    python scripts/correction_summary.py
    python scripts/correction_summary.py --input data/corrections/corrections.jsonl
"""

import argparse
import json
import sys
from collections import Counter
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_INPUT = PROJECT_ROOT / "data" / "corrections" / "corrections.jsonl"

ORDERED_ERROR_TYPES = [
    "no_correction",
    "ocr_error",
    "label_error",
    "bbox_error",
    "missing_region",
    "added_region",
]

# Types that represent a genuine human correction (not a clean pass-through)
CORRECTION_TYPES = {"ocr_error", "label_error", "bbox_error", "missing_region", "added_region"}


def _pct(part: int, total: int) -> str:
    if total == 0:
        return "  0.0%"
    return f"{100.0 * part / total:5.1f}%"


def _bar(part: int, total: int, width: int = 20) -> str:
    if total == 0:
        return " " * width
    filled = round(width * part / total)
    return "█" * filled + "░" * (width - filled)


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Summarise correction analysis from corrections.jsonl",
    )
    parser.add_argument(
        "--input", "-i", type=Path, default=DEFAULT_INPUT,
        help="Path to corrections.jsonl (default: data/corrections/corrections.jsonl)",
    )
    parser.add_argument(
        "--top", type=int, default=15,
        help="Number of top entries to show for tokens and label corrections (default: 15)",
    )
    args = parser.parse_args()

    if not args.input.exists():
        print(f"\nERROR: {args.input} not found.")
        print("Run 'python scripts/build_corrections.py' first.\n")
        sys.exit(1)

    # ── Load records ──────────────────────────────────────────────────────────
    records = []
    with open(args.input) as f:
        for lineno, line in enumerate(f, 1):
            line = line.strip()
            if not line:
                continue
            try:
                records.append(json.loads(line))
            except json.JSONDecodeError as exc:
                print(f"WARNING: skipping malformed line {lineno}: {exc}", file=sys.stderr)

    if not records:
        print(f"\nNo records found in {args.input}\n")
        sys.exit(0)

    # ── Aggregate ─────────────────────────────────────────────────────────────
    task_ids = {r["task_id"] for r in records}
    n_tasks = len(task_ids)
    n_records = len(records)

    # Regions where the model produced a prediction
    n_predicted = sum(1 for r in records if r.get("predicted_region") is not None)
    # Regions that needed any human correction
    n_corrected = sum(1 for r in records if r["error_type"] in CORRECTION_TYPES)

    by_type: Counter = Counter(r["error_type"] for r in records)

    # Average corrections per task
    corrections_per_task: Counter = Counter()
    for r in records:
        if r["error_type"] in CORRECTION_TYPES:
            corrections_per_task[r["task_id"]] += 1
    avg_corrections = (
        sum(corrections_per_task.values()) / n_tasks if n_tasks else 0.0
    )

    # Tasks with at least one correction vs clean tasks
    corrected_task_ids = set(corrections_per_task.keys())
    n_clean_tasks = n_tasks - len(corrected_task_ids)

    # Model version breakdown
    model_versions: Counter = Counter(
        r.get("model_version") for r in records if r.get("model_version")
    )

    # Label correction pairs (pred_label → human_label)
    label_corrections: Counter = Counter()
    for r in records:
        if r["error_type"] == "label_error":
            p = (r.get("predicted_region") or {}).get("label", "?")
            h = (r.get("corrected_region") or {}).get("label", "?")
            if p != h:
                label_corrections[(p, h)] += 1

    # Most frequent corrected tokens: words present in human text but absent in prediction
    corrected_tokens: Counter = Counter()
    for r in records:
        if r["error_type"] != "ocr_error":
            continue
        pred_text = ((r.get("predicted_region") or {}).get("text") or "").strip()
        human_text = ((r.get("corrected_region") or {}).get("text") or "").strip()
        pred_words = set(pred_text.split())
        for word in human_text.split():
            if word not in pred_words and len(word) > 1:
                corrected_tokens[word] += 1

    # Average character edit distance for OCR errors
    edit_distances = [
        r["diff_summary"]["char_edit_distance"]
        for r in records
        if r["error_type"] == "ocr_error" and r.get("diff_summary")
    ]
    avg_edit_dist = sum(edit_distances) / len(edit_distances) if edit_distances else 0.0

    # ── Render report ─────────────────────────────────────────────────────────
    DIV = "─" * 64
    WIDE = "═" * 64

    print()
    print(WIDE)
    print("  DOCBENCH  ·  CORRECTION ANALYSIS REPORT")
    print(WIDE)
    print(f"  Source : {args.input}")
    print(f"  Records: {n_records:,}")
    print(DIV)

    print("  OVERVIEW")
    print(DIV)
    print(f"  Tasks analyzed          : {n_tasks:>6,}")
    print(f"    Tasks with corrections: {len(corrected_task_ids):>6,}  ({_pct(len(corrected_task_ids), n_tasks)})")
    print(f"    Clean tasks           : {n_clean_tasks:>6,}  ({_pct(n_clean_tasks, n_tasks)})")
    print(f"  Regions predicted       : {n_predicted:>6,}")
    print(f"  Regions corrected       : {n_corrected:>6,}  ({_pct(n_corrected, n_records)})")
    print(f"  Avg corrections / task  : {avg_corrections:>8.2f}")
    if edit_distances:
        print(f"  Avg char edit distance  : {avg_edit_dist:>8.2f}  (OCR errors only)")
    print()

    print("  ERROR TYPE BREAKDOWN")
    print(DIV)
    print(f"  {'Type':<22}  {'Count':>6}  {'%':>6}  Bar")
    print(f"  {'─'*22}  {'─'*6}  {'─'*6}  {'─'*20}")
    for etype in ORDERED_ERROR_TYPES:
        count = by_type.get(etype, 0)
        print(f"  {etype:<22}  {count:>6,}  {_pct(count, n_records)}  {_bar(count, n_records)}")
    # Any unlisted types
    for etype, count in by_type.most_common():
        if etype not in ORDERED_ERROR_TYPES:
            print(f"  {etype:<22}  {count:>6,}  {_pct(count, n_records)}  {_bar(count, n_records)}")
    print()

    if model_versions:
        print("  MODEL VERSION BREAKDOWN")
        print(DIV)
        for version, count in model_versions.most_common():
            print(f"  {str(version):<36}  {count:>6,} records")
        print()

    if label_corrections:
        top_label = args.top
        print(f"  TOP {top_label} LABEL CORRECTIONS  (predicted → corrected by human)")
        print(DIV)
        print(f"  {'Predicted':<22}  {'Corrected':<22}  Count")
        print(f"  {'─'*22}  {'─'*22}  {'─'*5}")
        for (pred_lbl, human_lbl), count in label_corrections.most_common(top_label):
            print(f"  {pred_lbl:<22}  {human_lbl:<22}  {count:>5,}")
        print()

    if corrected_tokens:
        top_tokens = args.top
        print(f"  TOP {top_tokens} CORRECTED TOKENS  (words added/changed by human in OCR errors)")
        print(DIV)
        for token, count in corrected_tokens.most_common(top_tokens):
            print(f"  {token:<36}  {count:>5,}×")
        print()

    print(WIDE)
    print()


if __name__ == "__main__":
    main()
