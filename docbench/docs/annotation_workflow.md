# Annotation Workflow with Label Studio

This guide explains how to annotate document pages for DocBench using [Label Studio] with automated pre-annotation from PaddleOCR.

## Why You Need To Annotate

A benchmark needs **ground truth** — the correct, human-verified answer. When you run a parser on your PDF, it gives you its best guess at the text, tables, and layout. To know if that guess is right, you compare it against ground truth that a **human** created by looking at the original document.

```

PaddleOCR pre-annotation speeds this up — instead of drawing every box from scratch, you verify and correct machine-generated predictions.

## Getting Started

### Option A: Streamlit Web UI (recommended)

```bash
# Start all services
cd /home/kisa/semeh/docbench
make all-services

# Open Streamlit at http://localhost:8501
# Open Label Studio at http://localhost:8080
```

### Option B: Command Line

```bash
# 1. Register PDF (converts to images + creates annotation skeletons)
make register FILE=/path/to/document.pdf

# 2. Import images into Label Studio (automated, no manual upload)
make import

# 3. Annotate in Label Studio (verify/correct pre-annotations, then submit)
#    -> open http://localhost:8080

# 4. Run full pipeline (export -> convert -> autofill -> validate -> build GT)
make pipeline

# 5. (Phase 1) Build correction log and view analysis report
python scripts/build_corrections.py
python scripts/correction_summary.py
```

## Step 1: Start Services

Start Label Studio, ML backend, and ensure PaddleOCR is running:

```bash
# Start PaddleOCR (separate compose stack, uses PP-DocLayoutV3 + PaddleOCR-VL)
cd /home/kisa/document_parser/paddleocr
docker compose up -d

# Start Label Studio + ML backend + Streamlit
cd /home/kisa/semeh/docbench
make all-services
# -> Label Studio at http://localhost:8080
# -> ML backend at http://localhost:9090
# -> Streamlit at http://localhost:8501
```

## Step 2: Create a Project (first time only)

1. Open http://localhost:8080 and create an account (local only, each user creates their own)
2. Click **Create Project**, name it `DocBench`
3. Go to **Settings -> Labeling Interface -> Code** and paste:

```xml
<View>
  <Image name="image" value="$image"/>

  <RectangleLabels name="blocks" toName="image">
    <Label value="title" background="#FF6B6B"/>
    <Label value="text_block" background="#4ECDC4"/>
    <Label value="table" background="#45B7D1"/>
    <Label value="figure" background="#96CEB4"/>
    <Label value="figure_caption" background="#FFEAA7"/>
    <Label value="table_caption" background="#DDA0DD"/>
    <Label value="equation_isolated" background="#98D8C8"/>
    <Label value="header" background="#F7DC6F"/>
    <Label value="footer" background="#BB8FCE"/>
    <Label value="page_number" background="#AED6F1"/>
    <Label value="code_txt" background="#F1948A"/>
    <Label value="reference" background="#D5DBDB"/>
    <Label value="list_item" background="#A3E4D7"/>
    <Label value="page_footnote" background="#FAD7A0"/>
  </RectangleLabels>

  <TextArea name="transcription" toName="image"
            perRegion="true" editable="true"
            placeholder="Enter text content for this region..."
            maxSubmissions="1"/>
</View>
```

4. Go to **Settings -> Machine Learning -> Add Model**
   - URL: `http://ml-backend:9090`
   - Enable **"Retrieve predictions when loading a task automatically"**

That's it. No code changes needed — each user creates their own account on their own Label Studio instance.

> **Phase 1 — Prediction Logging:** Once the ML backend is connected, every time a task is loaded in Label Studio the backend automatically saves an immutable prediction snapshot to `data/predictions/{task_id}_{timestamp}.json`. These snapshots are used later by `scripts/build_corrections.py` to compare model output against what the human actually submitted.

## Step 3: Register and Import Documents

```bash
# Register a PDF (renders pages to PNG at 300 DPI)
make register FILE=/path/to/document.pdf

# Import all new images into Label Studio
make import

# Restart Label Studio to pick up new tasks
docker compose restart label-studio
```

For filenames with special characters (parentheses, etc.), run directly:
```bash
/home/kisa/miniconda3/bin/python3 scripts/register_document.py "/path/to/file (1).pdf"
make import
```

Or use the **Streamlit Upload page** at http://localhost:8501 — it handles everything automatically.

## Step 4: Annotate Each Page

Open a task in Label Studio. PaddleOCR predictions appear automatically — bounding boxes, labels, and OCR text are pre-filled.

**Your job is to verify and correct:**
1. Check that each bounding box is tight around its region
2. Verify the label is correct (e.g., `title` vs `text_block`)
3. Fix any OCR text errors in the transcription field
4. Add any regions PaddleOCR missed
5. Delete any false detections
6. Click **Submit**

> **Phase 1 — Snapshot timing:** The prediction snapshot is saved the moment Label Studio calls `/predict` (i.e. when you first open a task). Your edits are not recorded in the snapshot — only the original model output is. The human-corrected version is captured later during `make export`.

### Annotation order matters

The order regions appear in Label Studio becomes the reading order. Reorder if needed (top to bottom, left to right).

### For tables

PaddleOCR detects tables and provides HTML structure. Verify the HTML is correct in the transcription field:

```html
<table><tr><th>Header1</th><th>Header2</th></tr><tr><td>Cell1</td><td>Cell2</td></tr></table>
```

## Step 5: Run the Pipeline

After submitting all annotations:

```bash
make pipeline
```

This runs 5 steps automatically:
1. **Export** — queries Label Studio database directly (no manual JSON export)
2. **Convert** — transforms LS percentage coordinates to pixel polygons, strips markdown formatting from PaddleOCR text
3. **Autofill** — fills any remaining empty text fields from PDF text extraction, auto-detects document language
4. **Validate** — checks schema conformance, reading order, missing fields
5. **Build GT** — merges all annotations into OmniDocBench-compatible `docbench_gt.json`

Output: `data/ground_truth/docbench_gt.json`

### Phase 1: Build Correction Log

After running the pipeline, build the correction intelligence log:

```bash
# Compare model predictions vs human annotations
# Appends to data/corrections/corrections.jsonl (safe to re-run)
python scripts/build_corrections.py

# Print correction analysis report
python scripts/correction_summary.py
```

The report shows per-task and per-region metrics:

| Metric | Description |
|---|---|
| Correction rate | % of predicted regions the human changed |
| OCR errors | Text was corrected |
| Label errors | Class label was changed |
| BBox errors | Bounding box was meaningfully moved/resized |
| Missing regions | Model predicted a region the human deleted |
| Added regions | Human added a region the model missed |
| Top label swaps | Most frequent predicted → corrected label pairs |
| Top corrected tokens | Words most often introduced by human correction |

`build_corrections.py` is idempotent — re-running skips tasks already in the log. Delete `data/corrections/corrections.jsonl` to reprocess from scratch.

### Selective Ground Truth

You can choose which documents to include in the ground truth:

**Via Streamlit** — go to the Dataset page, select documents with checkboxes, click "Build Ground Truth"

**Via CLI:**
```bash
# Include only specific documents
python scripts/build_ground_truth.py --include fiscal_page_001 "Employee Benefit Plans_page_001"

# Include all annotated documents (default)
python scripts/build_ground_truth.py --annotated-only
```

## Multi-Language Support

DocBench auto-detects document language during the autofill step using Unicode character analysis. 
Language is set at the page level (`page_info.attributes.language`) and propagated to all text block and table attributes automatically.

## Step 7: Evaluate a Parser

Point your parser at `data/raw/` images, compare predictions against `data/ground_truth/docbench_gt.json`.

Standard metrics:
- **Text**: Edit Distance, BLEU, METEOR
- **Tables**: TEDS
- **Layout**: mAP/mAR
- **Reading order**: Edit Distance
