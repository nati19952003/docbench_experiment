#!/usr/bin/env python3
"""Compare PaddleOCR prediction snapshots against final human annotations.

Reads prediction snapshots from data/predictions/ and exported annotations from
data/exports/ls_export.json (output of export_labelstudio.py).

For each submitted task that has a matching prediction snapshot, matches
predicted regions to human regions using IoU, classifies each correction type,
and appends structured records to data/corrections/corrections.jsonl.

Output is append-only — tasks already written to the log are skipped on re-run.

Usage:
    python scripts/build_corrections.py
    python scripts/build_corrections.py --export data/exports/ls_export.json
    python scripts/build_corrections.py --predictions-dir data/predictions --output data/corrections/corrections.jsonl
"""

import argparse
import json
import logging
import sys
from datetime import datetime, timezone
from pathlib import Path

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
log = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent.parent
PREDICTIONS_DIR = PROJECT_ROOT / "data" / "predictions"
EXPORTS_DIR = PROJECT_ROOT / "data" / "exports"
CORRECTIONS_DIR = PROJECT_ROOT / "data" / "corrections"
DEFAULT_EXPORT = EXPORTS_DIR / "ls_export.json"
DEFAULT_OUTPUT = CORRECTIONS_DIR / "corrections.jsonl"

# IoU thresholds
IOU_MATCH_THRESHOLD = 0.5       # Minimum overlap to consider two regions the same
IOU_BBOX_CHANGE_THRESHOLD = 0.9  # Below this, bounding box is considered meaningfully shifted


# ── Geometry ──────────────────────────────────────────────────────────────────

def _iou(r1: dict, r2: dict) -> float:
    """Intersection over Union for two Label Studio percentage rectangles.

    Both r1 and r2 must have keys: x, y, width, height (all in percent, 0–100).
    """
    x1_min, y1_min = r1["x"], r1["y"]
    x1_max, y1_max = x1_min + r1["width"], y1_min + r1["height"]
    x2_min, y2_min = r2["x"], r2["y"]
    x2_max, y2_max = x2_min + r2["width"], y2_min + r2["height"]

    ix_min = max(x1_min, x2_min)
    iy_min = max(y1_min, y2_min)
    ix_max = min(x1_max, x2_max)
    iy_max = min(y1_max, y2_max)

    if ix_max <= ix_min or iy_max <= iy_min:
        return 0.0

    inter = (ix_max - ix_min) * (iy_max - iy_min)
    area1 = r1["width"] * r1["height"]
    area2 = r2["width"] * r2["height"]
    union = area1 + area2 - inter
    return inter / union if union > 0 else 0.0


# ── Edit distance ─────────────────────────────────────────────────────────────

def _levenshtein(s1: str, s2: str) -> int:
    """Character-level Levenshtein distance (memory-efficient two-row DP)."""
    if s1 == s2:
        return 0
    m, n = len(s1), len(s2)
    if m == 0:
        return n
    if n == 0:
        return m
    prev = list(range(n + 1))
    curr = [0] * (n + 1)
    for i in range(1, m + 1):
        curr[0] = i
        for j in range(1, n + 1):
            cost = 0 if s1[i - 1] == s2[j - 1] else 1
            curr[j] = min(prev[j] + 1, curr[j - 1] + 1, prev[j - 1] + cost)
        prev, curr = curr, prev
    return prev[n]


# ── Label Studio result parsing ───────────────────────────────────────────────

def _parse_ls_regions(result: list) -> list[dict]:
    """Extract rectangular regions from a Label Studio result list.

    Groups rectanglelabels with their linked textarea entries by shared region id.
    Returns a list of dicts: {id, label, x, y, width, height, text}.
    """
    rects: dict[str, dict] = {}
    texts: dict[str, str] = {}

    for item in result:
        rid = item.get("id", "")
        item_type = item.get("type", "")
        value = item.get("value", {})

        if item_type == "rectanglelabels":
            labels = value.get("rectanglelabels", [])
            rects[rid] = {
                "id": rid,
                "label": labels[0] if labels else "",
                "x": value.get("x", 0.0),
                "y": value.get("y", 0.0),
                "width": value.get("width", 0.0),
                "height": value.get("height", 0.0),
                "text": "",
            }
        elif item_type == "textarea":
            text_list = value.get("text", [])
            texts[rid] = text_list[0] if text_list else ""

    for rid, region in rects.items():
        region["text"] = texts.get(rid, "")

    return list(rects.values())


# ── Region matching ───────────────────────────────────────────────────────────

def _match_regions(
    pred_regions: list[dict],
    human_regions: list[dict],
) -> tuple[list[tuple[dict, dict, float]], list[dict], list[dict]]:
    """Greedy best-IoU matching between predicted and human regions.

    Returns:
        matched:  [(pred, human, iou)] pairs where IoU >= IOU_MATCH_THRESHOLD
        missing:  predicted regions with no sufficient human overlap (model hallucination)
        added:    human regions with no sufficient predicted overlap (model miss)
    """
    used_human: set[str] = set()
    matched = []
    missing = []

    for pred in pred_regions:
        best_iou = 0.0
        best_human = None
        for human in human_regions:
            if human["id"] in used_human:
                continue
            score = _iou(pred, human)
            if score > best_iou:
                best_iou = score
                best_human = human

        if best_human is not None and best_iou >= IOU_MATCH_THRESHOLD:
            used_human.add(best_human["id"])
            matched.append((pred, best_human, best_iou))
        else:
            missing.append(pred)

    added = [h for h in human_regions if h["id"] not in used_human]
    return matched, missing, added


# ── Error classification ──────────────────────────────────────────────────────

def _classify(pred: dict, human: dict, iou: float) -> tuple[str, dict]:
    """Classify the type of correction applied to a matched region pair.

    Priority: label_error > ocr_error > bbox_error > no_correction.
    All changed dimensions are recorded in diff_summary regardless of primary type.

    Returns:
        error_type:   one of "label_error", "ocr_error", "bbox_error", "no_correction"
        diff_summary: dict with per-dimension change flags and distances
    """
    label_changed = pred["label"] != human["label"]
    text_changed = pred["text"].strip() != human["text"].strip()
    bbox_changed = iou < IOU_BBOX_CHANGE_THRESHOLD

    if label_changed:
        error_type = "label_error"
    elif text_changed:
        error_type = "ocr_error"
    elif bbox_changed:
        error_type = "bbox_error"
    else:
        error_type = "no_correction"

    edit_dist = _levenshtein(pred["text"], human["text"]) if text_changed else 0

    diff_summary = {
        "label_changed": label_changed,
        "text_changed": text_changed,
        "bbox_changed": bbox_changed,
        "iou": round(iou, 4),
        "pred_label": pred["label"],
        "human_label": human["label"],
        "char_edit_distance": edit_dist,
    }
    return error_type, diff_summary


# ── Snapshot loading ──────────────────────────────────────────────────────────

def _load_snapshots(predictions_dir: Path) -> dict:
    """Load all prediction snapshots; keep the latest one per task_id.

    Returns dict mapping task_id → snapshot dict.
    """
    by_task: dict = {}
    if not predictions_dir.exists():
        return {}

    for path in sorted(predictions_dir.glob("*.json")):
        try:
            with open(path) as f:
                snap = json.load(f)
        except (json.JSONDecodeError, OSError) as exc:
            log.warning("Skipping snapshot %s: %s", path.name, exc)
            continue

        tid = snap.get("task_id", path.stem)
        ts = snap.get("timestamp", "")
        existing_ts = by_task.get(tid, {}).get("timestamp", "")
        if ts >= existing_ts:
            by_task[tid] = snap

    return by_task


def _load_processed_task_ids(output_path: Path) -> set:
    """Return the set of task_ids already written to the corrections JSONL."""
    if not output_path.exists():
        return set()

    ids: set = set()
    with open(output_path) as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                rec = json.loads(line)
                ids.add(rec.get("task_id"))
            except json.JSONDecodeError:
                pass
    return ids


# ── Main ──────────────────────────────────────────────────────────────────────

def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build append-only correction records from prediction snapshots + LS export",
    )
    parser.add_argument(
        "--predictions-dir", type=Path, default=PREDICTIONS_DIR,
        help="Directory containing prediction snapshot JSON files",
    )
    parser.add_argument(
        "--export", type=Path, default=DEFAULT_EXPORT,
        help="Label Studio export JSON (output of export_labelstudio.py)",
    )
    parser.add_argument(
        "--output", type=Path, default=DEFAULT_OUTPUT,
        help="Append-only output JSONL file",
    )
    args = parser.parse_args()

    # ── Load inputs ───────────────────────────────────────────────────────────
    if not args.export.exists():
        log.error("Export file not found: %s  — run 'make export' first", args.export)
        sys.exit(1)

    with open(args.export) as f:
        export_tasks = json.load(f)
    log.info("Loaded %d tasks from %s", len(export_tasks), args.export)

    snapshots = _load_snapshots(args.predictions_dir)
    log.info("Loaded %d prediction snapshot(s) from %s", len(snapshots), args.predictions_dir)

    if not snapshots:
        log.warning(
            "No prediction snapshots found — ensure the ML backend was running when "
            "tasks were loaded in Label Studio, and that data/predictions/ is mounted.",
        )

    already_processed = _load_processed_task_ids(args.output)
    log.info("%d task(s) already in corrections log (will skip)", len(already_processed))

    args.output.parent.mkdir(parents=True, exist_ok=True)

    n_tasks = n_records = n_skipped = n_no_snap = 0

    with open(args.output, "a") as out_f:
        for task in export_tasks:
            task_id = task.get("id")

            if task_id in already_processed:
                n_skipped += 1
                continue

            annotations = task.get("annotations", [])
            if not annotations:
                continue

            snap = snapshots.get(task_id)
            if snap is None:
                n_no_snap += 1
                log.debug("No snapshot for task %s — skipping (not yet logged by ML backend)", task_id)
                continue

            human_result = annotations[-1].get("result", [])
            human_regions = _parse_ls_regions(human_result)
            pred_regions = _parse_ls_regions(snap.get("ls_results", []))

            doc_id = snap.get("document_id", "")
            model_version = snap.get("model_version", "")
            snap_ts = snap.get("timestamp", "")
            image_path = snap.get("image_path", "")

            matched, missing, added = _match_regions(pred_regions, human_regions)

            # Matched pairs: classify correction type
            for pred, human, iou_score in matched:
                error_type, diff_summary = _classify(pred, human, iou_score)
                rec = {
                    "task_id": task_id,
                    "doc_id": doc_id,
                    "model_version": model_version,
                    "timestamp": snap_ts,
                    "error_type": error_type,
                    "image_path": image_path,
                    "predicted_region": pred,
                    "corrected_region": human,
                    "diff_summary": diff_summary,
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_records += 1

            # Missing regions: model predicted, human removed (hallucination)
            for pred in missing:
                rec = {
                    "task_id": task_id,
                    "doc_id": doc_id,
                    "model_version": model_version,
                    "timestamp": snap_ts,
                    "error_type": "missing_region",
                    "image_path": image_path,
                    "predicted_region": pred,
                    "corrected_region": None,
                    "diff_summary": {},
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_records += 1

            # Added regions: human annotated, model missed (false negative)
            for human in added:
                rec = {
                    "task_id": task_id,
                    "doc_id": doc_id,
                    "model_version": model_version,
                    "timestamp": snap_ts,
                    "error_type": "added_region",
                    "image_path": image_path,
                    "predicted_region": None,
                    "corrected_region": human,
                    "diff_summary": {},
                }
                out_f.write(json.dumps(rec, ensure_ascii=False) + "\n")
                n_records += 1

            n_tasks += 1

    log.info(
        "Done — tasks processed: %d | skipped (already logged): %d | skipped (no snapshot): %d",
        n_tasks, n_skipped, n_no_snap,
    )
    log.info("Records appended: %d → %s", n_records, args.output)


if __name__ == "__main__":
    main()
