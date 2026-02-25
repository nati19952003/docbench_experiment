"""Configuration constants for the ML backend."""

import os

# PaddleOCR parser API URL
PADDLEOCR_URL = os.getenv("PADDLEOCR_URL", "http://host.docker.internal:17000/parse")
PADDLEOCR_TIMEOUT = float(os.getenv("PADDLEOCR_TIMEOUT", "120.0"))

# Local path where page images are mounted (shared volume with Label Studio)
IMAGE_DIR = os.getenv("IMAGE_DIR", "/data/raw")

# Directory where prediction snapshots are written (Phase 1 correction logging)
PREDICTIONS_DIR = os.getenv("PREDICTIONS_DIR", "/data/predictions")

# PP-DocLayoutV3 labels → DocBench/OmniDocBench category_type mapping
LABEL_MAP: dict[str, str] = {
    # Primary mappings (most common PaddleOCR block_label values)
    "text": "text_block",
    "table": "table",
    "image": "figure",
    "heading": "title",
    # PP-DocLayoutV3 extended labels
    "document title": "title",
    "paragraph title": "title",
    "header": "header",
    "footer": "footer",
    "page number": "page_number",
    "page_number": "page_number",
    "references": "reference",
    "reference": "reference",
    "formula": "equation_isolated",
    "equation": "equation_isolated",
    "formula number": "equation_isolated",
    "footnote": "page_footnote",
    "footnotes": "page_footnote",
    "figure caption": "figure_caption",
    "figure_caption": "figure_caption",
    "table caption": "table_caption",
    "table_caption": "table_caption",
    "figure": "figure",
    "seal": "figure",
    "chart": "figure",
    "algorithm": "code_txt",
    "code": "code_txt",
    "list": "list_item",
    "sidebar text": "list_item",
    "abstract": "text_block",
    "table of contents": "list_item",
    "paragraph_title": "title",
    "doc_title": "title",
    "number": "page_number",
    "vision_footnote": "page_footnote",
    "footer_image": "footer",
}

DEFAULT_LABEL = "text_block"

# Label Studio annotation config names (must match the XML template)
LS_RECT_NAME = "blocks"
LS_TEXT_NAME = "transcription"
LS_IMAGE_NAME = "image"

MODEL_VERSION = "paddleocr-v3"
