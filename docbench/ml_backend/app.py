"""Label Studio ML Backend for PaddleOCR pre-annotation.

Thin adapter: receives tasks from Label Studio, sends images to the
existing PaddleOCR parser API, converts the response to LS prediction
format. No OCR logic here — just format conversion.
"""

import json
import logging
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from urllib.parse import urlparse, parse_qs, unquote

import httpx
from fastapi import FastAPI
from PIL import Image

from config import PADDLEOCR_URL, PADDLEOCR_TIMEOUT, IMAGE_DIR, MODEL_VERSION, PREDICTIONS_DIR
from convert import convert_parse_response

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
logging.basicConfig(
    level=getattr(logging, LOG_LEVEL),
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
log = logging.getLogger(__name__)

app = FastAPI(title="DocBench ML Backend", version=MODEL_VERSION)


def _resolve_image_path(image_url: str) -> Path | None:
    """Extract local file path from Label Studio image URL.

    LS local file URLs look like:
      /data/local-files/?d=fiscal_page_001.png
      /data/upload/1/bacfa337-fiscal_page_001.png
    """
    parsed = urlparse(image_url)

    # Local files: /data/local-files/?d=filename.png
    if "d=" in (parsed.query or ""):
        filename = parse_qs(parsed.query)["d"][0]
        return Path(IMAGE_DIR) / filename

    # Upload path: extract filename from URL path
    # URL-decode percent-encoded filenames (e.g. Korean characters uploaded via Label Studio)
    filename = unquote(Path(parsed.path).name)
    if not filename:
        return None

    # Strip Label Studio 8-char hex prefix if present (e.g., bacfa337-fiscal.png)
    m = re.match(r"^[0-9a-f]{8}-(.+)$", filename)
    if m:
        filename = m.group(1)

    candidate = Path(IMAGE_DIR) / filename
    if candidate.exists():
        return candidate

    # LS replaces spaces with underscores on upload — try restoring spaces
    candidate_spaces = Path(IMAGE_DIR) / filename.replace("_", " ")
    if candidate_spaces.exists():
        return candidate_spaces

    # Partial match: find a file whose name (with spaces→underscores) matches
    norm = filename.replace(" ", "_").lower()
    for p in Path(IMAGE_DIR).iterdir():
        if p.name.replace(" ", "_").lower() == norm:
            return p

    return candidate  # return original (will trigger "not found" warning)


def _get_image_dimensions(path: Path):
    """Get image width and height."""
    with Image.open(path) as img:
        return img.size  # (width, height)


def _save_prediction_snapshot(
    task_id: int | str,
    image_url: str,
    image_path: Path | None,
    ls_results: list[dict],
    parse_data: dict,
) -> None:
    """Persist an immutable prediction snapshot to data/predictions/.

    Called immediately before returning predictions to Label Studio.
    Failures are logged but never propagate — inference must not be interrupted.
    """
    try:
        predictions_dir = Path(PREDICTIONS_DIR)
        predictions_dir.mkdir(parents=True, exist_ok=True)

        ts = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        out_path = predictions_dir / f"{task_id}_{ts}.json"

        # Derive a clean document_id from the image URL
        raw_name = Path(image_url).name if image_url else ""
        prefix_match = re.match(r"^[0-9a-f]{8}-(.+)$", raw_name)
        clean_name = prefix_match.group(1) if prefix_match else raw_name
        doc_id = Path(clean_name).stem if clean_name else ""

        # Attempt to extract page number from doc_id (e.g. "report_page_003" → 3)
        page_match = re.search(r"_page_(\d+)$", doc_id)
        page_no = int(page_match.group(1)) if page_match else None

        snapshot = {
            "task_id": task_id,
            "document_id": doc_id,
            "image_path": clean_name,
            "page_number": page_no,
            "model_version": MODEL_VERSION,
            "timestamp": datetime.now(timezone.utc).isoformat(),
            "ls_results": ls_results,
            "raw_paddleocr": parse_data,
        }

        with open(out_path, "w") as f:
            json.dump(snapshot, f, ensure_ascii=False)

        log.debug("Prediction snapshot saved: %s", out_path.name)

    except Exception as exc:  # noqa: BLE001
        log.warning("Failed to save prediction snapshot (task %s): %s", task_id, exc)


@app.post("/predict")
async def predict(request: dict):
    """Label Studio ML Backend /predict endpoint.

    Receives task data, sends image to PaddleOCR, returns predictions.
    """
    tasks = request.get("tasks", [])
    if not tasks:
        return {"results": []}

    task = tasks[0]
    image_url = task.get("data", {}).get("image", "")

    if not image_url:
        log.warning("Task %s has no image URL", task.get("id"))
        return {"results": [{"model_version": MODEL_VERSION, "result": []}]}

    # Resolve local image path
    image_path = _resolve_image_path(image_url)
    if not image_path or not image_path.exists():
        log.warning("Image not found: %s (resolved to %s)", image_url, image_path)
        return {"results": [{"model_version": MODEL_VERSION, "result": []}]}

    log.info("Processing: %s", image_path.name)

    # Get image dimensions for coordinate conversion
    img_width, img_height = _get_image_dimensions(image_path)

    # Send to PaddleOCR parser
    try:
        async with httpx.AsyncClient(timeout=PADDLEOCR_TIMEOUT) as client:
            with open(image_path, "rb") as f:
                response = await client.post(
                    PADDLEOCR_URL,
                    files={"file": (image_path.name, f, "image/png")},
                )
            response.raise_for_status()
            parse_data = response.json()
    except httpx.HTTPError as e:
        log.error("PaddleOCR request failed: %s", e)
        return {"results": [{"model_version": MODEL_VERSION, "result": []}]}

    if parse_data.get("status") != "SUCCESS":
        log.warning("PaddleOCR returned status=%s: %s",
                     parse_data.get("status"), parse_data.get("error"))
        return {"results": [{"model_version": MODEL_VERSION, "result": []}]}

    # Convert to Label Studio format
    ls_results = convert_parse_response(parse_data, img_width, img_height)

    # Phase 1: persist immutable prediction snapshot for correction analysis
    _save_prediction_snapshot(
        task_id=task.get("id", "unknown"),
        image_url=image_url,
        image_path=image_path,
        ls_results=ls_results,
        parse_data=parse_data,
    )

    return {"results": [{"model_version": MODEL_VERSION, "result": ls_results}]}


@app.post("/setup")
async def setup(request: dict = None):
    """Label Studio calls this when connecting the ML backend."""
    return {"model_version": MODEL_VERSION}


@app.get("/health")
async def health():
    """Health check."""
    return {"status": "UP", "model_version": MODEL_VERSION}
