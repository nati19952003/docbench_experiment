# DocBench — Document Parsing Benchmark Toolkit

made for building, annotating, and maintaining evaluation datasets for document parsing. Output is compatible with [OmniDocBench](https://github.com/opendatalab/OmniDocBench).

## How It Works

```
PDF -> Register -> Import to Label Studio -> PaddleOCR pre-annotates -> Human verifies -> Pipeline -> OmniDocBench GT
```

1. You register a PDF — it gets rendered to page images
2. Images are imported into Label Studio automatically
3. PaddleOCR (PP-DocLayoutV3) detects layout regions, labels them, and extracts text
4. You verify and correct the predictions in Label Studio
5. One command runs the full pipeline: export, convert, autofill, validate, build ground truth

## Quick Start

```bash
# 1. Start PaddleOCR
cd /home/kisa/document_parser/paddleocr
docker compose up -d

# 2. Start all DocBench services (Label Studio + ML backend + Streamlit)
cd /home/kisa/semeh/docbench
make all-services

# 3. First time: create project in Label Studio (http://localhost:8080)
#    -> configure labeling template + add ML backend (see docs/annotation_workflow.md)

# 4. Register a PDF
make register FILE=/path/to/document.pdf

# 5. Import images into Label Studio
make import
docker compose restart label-studio

# 6. Annotate in Label Studio (verify PaddleOCR predictions, then submit)

# 7. Build ground truth
make pipeline
```

Output: `data/ground_truth/docbench_gt.json` (OmniDocBench-compatible)

### Streamlit Web UI

A web interface is available at **http://localhost:8501** after running `make all-services`.

## ML Backend: PaddleOCR Pre-Annotation

The ML backend is a FastAPI adapter that connects Label Studio to an external PaddleOCR parser. It contains no OCR logic — it sends page images to PaddleOCR and converts the response to Label Studio's annotation format.

### Architecture

```
Label Studio (8080)
      | POST /predict
      v
ML Backend (9090)          <- FastAPI adapter, format conversion only
      | POST /parse
      v
PaddleOCR Parser (8100)    <- PP-DocLayoutV3 layout detection + PaddleOCR-VL text recognition
      |
      v
Detected regions, labels, bounding boxes, OCR text, table HTML
```

- **PP-DocLayoutV3** detects 23 layout element types (text, table, figure, header, etc.)
- **PaddleOCR-VL** performs text recognition on detected regions
- The ML backend maps PaddleOCR labels to DocBench's 14 category types
- Markdown formatting (headings, bold/italic) from PaddleOCR is automatically stripped
- Docker networking connects the ML backend to PaddleOCR via the `paddleocr_default` network

## Automated Scripts

All automation scripts work via `docker exec` into the Label Studio container — no API tokens needed.

| Script | What it does |
|---|---|
| `import_labelstudio.py` | Copies images into LS upload dir, creates task + file records in SQLite |
| `export_labelstudio.py` | Queries LS SQLite for submitted annotations, writes JSON export |
| `convert_labelstudio.py` | Converts LS percentage-based rectangles to pixel-coordinate polygons, strips markdown |
| `autofill_text.py` | Fills empty text fields from PDFs via PyMuPDF, auto-detects document language |
| `build_ground_truth.py` | Transforms internal format to OmniDocBench-compatible flat JSON array |

---

## Multi-Language Support

DocBench auto-detects document language during the autofill step using Unicode character analysis. 

---

## Selective Ground Truth

You can choose which documents to include in the final ground truth:

**Via Streamlit UI** — Dataset page with checkboxes for each document

**Via CLI:**
```bash
# All annotated documents
python scripts/build_ground_truth.py --annotated-only

# Specific documents only
python scripts/build_ground_truth.py --include fiscal_page_001 "Employee Benefit Plans_page_001"
```

---

## OmniDocBench Compatibility

The ground truth output (`docbench_gt.json`) follows the OmniDocBench format:

- **Flat JSON array** of page objects (not nested under `documents`)
- Uses `page_attribute` with values like `research_report`, `english`, `single_column`
- Text blocks include `text_language`, `text_background`, `text_rotate` attributes
- Tables include 8 attributes: `table_layout`, `with_span`, `line`, `language`, `include_equation`, `include_photo`, `include_background`, `with_structured_text`
- Table HTML is normalized (no `border`/`style` attributes)
- Relations use `extra.relation` with `parent_son` / `truncated` types

---

## Makefile Reference

```
make help               Show all commands
make register FILE=...  Register a single PDF or image
make register-batch DIR=...  Register all files in a folder
make import             Import images into Label Studio
make export             Export annotations from Label Studio
make validate           Validate dataset
make validate-strict    Validate (warnings = errors)
make pipeline           Full pipeline: export -> convert -> autofill -> validate -> build GT
make ground-truth       Build GT (annotated only)
make ground-truth-all   Build GT (all documents)
make label-studio       Start Label Studio + ML backend
make label-studio-stop  Stop Label Studio + ML backend
make all-services       Start all services (Label Studio + ML backend + Streamlit)
make streamlit          Start Streamlit UI only
make streamlit-stop     Stop Streamlit UI
make build              Build Docker image
make clean              Remove generated files
```

---

## New User Setup

When a new user clones this repository:

1. `make all-services` — starts Label Studio, ML backend, and Streamlit
2. Open http://localhost:8080 — create a Label Studio account (first-time setup screen)
3. Create a project, paste the XML labeling template from `docs/annotation_workflow.md`
4. Add ML backend: Settings -> Machine Learning -> Add Model -> `http://ml-backend:9090`
5. Enable "Retrieve predictions when loading a task automatically"
6. Start uploading PDFs via Streamlit (http://localhost:8501) or CLI

No code changes needed. Each user gets their own Label Studio account on their instance.

---

## Schema Reference

Full definition: `schemas/ground_truth_schema.json`

---

## Phase 1: Prediction Logging & Correction Analysis

DocBench includes a structured correction intelligence layer that automatically
records what the model predicted and what the human changed, building an
auditable, training-ready correction dataset over time.

### How It Works

```
Label Studio loads task
      │  POST /predict
      ▼
ML Backend calls PaddleOCR → converts result → saves snapshot to data/predictions/
      │
      └─ (human corrects in Label Studio, clicks Submit)

make pipeline         ← export + convert + autofill + validate + build GT
      │
python scripts/build_corrections.py   ← match snapshots vs human annotations
      │  output: data/corrections/corrections.jsonl  (append-only)
      │
python scripts/correction_summary.py  ← print metrics report
```

### Step-by-step

```bash
# 1. Normal pipeline (exports annotations, builds ground truth)
make pipeline

# 2. Build correction records (append-only, safe to re-run)
python scripts/build_corrections.py

# 3. Print correction analysis report
python scripts/correction_summary.py
```

### Prediction Snapshots (`data/predictions/`)

Every time Label Studio loads a task, the ML backend saves an immutable snapshot:

```
data/predictions/{task_id}_{timestamp}.json
```

Each file contains:

| Field | Description |
|---|---|
| `task_id` | Label Studio task ID |
| `document_id` | Document stem (e.g. `fiscal_page_001`) |
| `page_number` | Page number (parsed from filename) |
| `model_version` | Model identifier (e.g. `paddleocr-v3`) |
| `timestamp` | UTC ISO-8601 timestamp |
| `image_path` | Source image filename |
| `ls_results` | Full Label Studio prediction (rectangles + text) |
| `raw_paddleocr` | Raw PaddleOCR parser response |

Files are never overwritten. A new file is written on every `/predict` call.

### Correction Records (`data/corrections/corrections.jsonl`)

Each line is a JSON record for one region pair:

| Field | Description |
|---|---|
| `task_id` | Label Studio task ID |
| `doc_id` | Document identifier |
| `model_version` | Model that made the prediction |
| `timestamp` | Prediction snapshot timestamp |
| `error_type` | See table below |
| `image_path` | Source image filename |
| `predicted_region` | Model's region (label, bbox %, text) |
| `corrected_region` | Human's final region |
| `diff_summary` | `label_changed`, `text_changed`, `bbox_changed`, `iou`, `char_edit_distance` |

**Error types:**

| Type | Meaning |
|---|---|
| `no_correction` | Region accepted as-is |
| `ocr_error` | Text was changed |
| `label_error` | Class label was changed (label takes priority over text) |
| `bbox_error` | Box was moved/resized significantly (IoU < 0.9) |
| `missing_region` | Model detected a region the human removed |
| `added_region` | Human added a region the model missed |

### Notes

- `build_corrections.py` is **idempotent** — re-running skips already-logged task IDs.
- Tasks with no matching snapshot (annotated before Phase 1 was deployed) are skipped with a warning.
- The JSONL log is append-only; delete it to reprocess from scratch.
- IoU match threshold: **0.5** (configurable in `scripts/build_corrections.py`).
