"""
Stage 1 — File Ingestion & Parsing Engine

Routes files by extension to the correct extractor:
  .pdf          → extract_pdf()   text layer via pdfplumber;
                                  scanned pages → future free vision lane
  .xlsx / .xls  → extract_excel() all sheets, cell values, headers → Markdown tables
  .docx         → extract_word()  headings/tables/paragraphs → Markdown
  .csv          → plain UTF-8 read
  .txt / .md / code → plain UTF-8 read
  images        → base64-encode → vision block (no text extraction)

Returns a ParsedDocument dataclass with:
  text      : str                 — extracted text (Markdown-formatted for tables)
  images    : list[dict]          — base64 vision blocks for scanned pages / photo uploads
  metadata  : dict                — filename, file_type, page_count, sheet_names, etc.
  token_estimate : int            — rough token count (chars / 4)
"""

from __future__ import annotations

import base64
import hashlib
import io
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

# ── Constants ─────────────────────────────────────────────────────────────────

IMAGE_EXTENSIONS   = {".png", ".jpg", ".jpeg", ".gif", ".webp", ".bmp"}
PDF_EXTENSION      = ".pdf"
EXCEL_EXTENSIONS   = {".xlsx", ".xls"}
WORD_EXTENSION     = ".docx"
TEXT_EXTENSIONS    = {
    ".txt", ".md", ".csv", ".yaml", ".yml", ".toml",
    ".json", ".html", ".css", ".scss", ".xml",
    ".py", ".js", ".ts", ".tsx", ".jsx",
    ".java", ".go", ".rs", ".cpp", ".c", ".h",
}

# Rough token limit for "inline full document" mode (Stage 3).
# Documents above this are routed to RAG (Stage 5) instead.
INLINE_TOKEN_LIMIT = 30_000


# ── Data Model ────────────────────────────────────────────────────────────────

@dataclass
class ParsedDocument:
    """Result of parsing a single uploaded file."""
    filename:       str
    file_type:      str                      # "pdf", "excel", "word", "image", "text"
    text:           str = ""                 # Extracted text (Markdown-formatted)
    images:         list[dict] = field(default_factory=list)  # vision blocks
    metadata:       dict[str, Any] = field(default_factory=dict)
    token_estimate: int = 0                  # rough estimate (len(text) // 4)
    is_large:       bool = False             # True → use RAG, not full inline

    def __post_init__(self) -> None:
        if not self.token_estimate and self.text:
            self.token_estimate = len(self.text) // 4
        self.is_large = self.token_estimate > INLINE_TOKEN_LIMIT

    def to_context_block(self) -> str:
        """Format the document text as an XML-style context block for prompt injection."""
        if not self.text:
            return ""
        fname = self.filename
        ftype = self.file_type.upper()
        return (
            f"\n<document filename=\"{fname}\" type=\"{ftype}\">\n"
            f"{self.text}\n"
            f"</document>\n"
        )


# ── Public API ────────────────────────────────────────────────────────────────

def parse_file(file_path: str) -> ParsedDocument:
    """
    Parse a file and return a ParsedDocument.
    Automatically routes by file extension.
    Never raises — degrades gracefully on extraction errors.
    """
    path = Path(file_path)
    ext  = path.suffix.lower()
    name = path.name

    if ext == PDF_EXTENSION:
        return _parse_pdf(path, name)
    elif ext in EXCEL_EXTENSIONS:
        return _parse_excel(path, name)
    elif ext == WORD_EXTENSION:
        return _parse_word(path, name)
    elif ext in IMAGE_EXTENSIONS:
        return _parse_image(path, name)
    else:
        # Plain text / code / CSV / etc.
        return _parse_text(path, name)


# ── PDF Extraction ────────────────────────────────────────────────────────────

def _parse_pdf(path: Path, name: str) -> ParsedDocument:
    """
    Extract text from a PDF using pdfplumber.
    - Digital PDF: text layer extracted page by page.
    - Scanned PDF (empty text layer): page rendered as image → vision block.
    Preserves page structure with "--- Page N ---" markers.
    """
    pages_text: list[str] = []
    vision_blocks: list[dict] = []
    scanned_pages: list[int] = []

    try:
        import pdfplumber
    except ImportError:
        return ParsedDocument(
            filename=name,
            file_type="pdf",
            text="[PDF parsing unavailable — install pdfplumber: pip install pdfplumber]",
            metadata={"error": "pdfplumber not installed"},
        )

    try:
        with pdfplumber.open(str(path)) as pdf:
            total_pages = len(pdf.pages)
            for i, page in enumerate(pdf.pages, start=1):
                page_text = page.extract_text() or ""
                if len(page_text.strip()) < 30:
                    # Likely scanned — mark for vision fallback
                    scanned_pages.append(i)
                    pages_text.append(f"--- Page {i} (scanned — see image block) ---")
                    # Render page as image for vision
                    try:
                        img = page.to_image(resolution=100)
                        buf = io.BytesIO()
                        img.original.save(buf, format="JPEG", quality=70)
                        b64 = base64.b64encode(buf.getvalue()).decode()
                        vision_blocks.append({
                            "type": "image_url",
                            "image_url": {
                                "url": f"data:image/jpeg;base64,{b64}",
                                "detail": "auto",
                            },
                            "page": i,
                        })
                    except Exception:
                        pass
                else:
                    pages_text.append(f"--- Page {i} ---\n{page_text.strip()}")

        # Also try to extract tables
        table_sections: list[str] = []
        with pdfplumber.open(str(path)) as pdf:
            for i, page in enumerate(pdf.pages, start=1):
                for table in (page.extract_tables() or []):
                    md_rows = _table_to_markdown(table)
                    if md_rows:
                        table_sections.append(f"[Table on page {i}]\n{md_rows}")

        full_text = "\n\n".join(pages_text)
        if table_sections:
            full_text += "\n\n## Extracted Tables\n\n" + "\n\n".join(table_sections)

        return ParsedDocument(
            filename=name,
            file_type="pdf",
            text=full_text,
            images=vision_blocks,
            metadata={
                "page_count":    total_pages,
                "scanned_pages": scanned_pages,
                "has_vision":    len(vision_blocks) > 0,
            },
        )

    except Exception as e:
        return ParsedDocument(
            filename=name,
            file_type="pdf",
            text=f"[PDF extraction failed: {e}]",
            metadata={"error": str(e)},
        )


# ── Excel Extraction ──────────────────────────────────────────────────────────

def _parse_excel(path: Path, name: str) -> ParsedDocument:
    """
    Extract all sheets from an Excel file using openpyxl.
    - Preserves sheet names as section headers.
    - Cell values are read as computed (not formula strings).
    - Column headers preserved as Markdown table headers.
    - Named ranges are noted in metadata.
    """
    try:
        import openpyxl
    except ImportError:
        return ParsedDocument(
            filename=name,
            file_type="excel",
            text="[Excel parsing unavailable — install openpyxl: pip install openpyxl]",
            metadata={"error": "openpyxl not installed"},
        )

    try:
        # data_only=True reads computed cell values, not formula strings
        wb = openpyxl.load_workbook(str(path), data_only=True, read_only=True)
        sections: list[str] = []
        sheet_names = wb.sheetnames

        for sheet_name in sheet_names:
            ws = wb[sheet_name]
            rows = list(ws.iter_rows(values_only=True))

            if not rows:
                sections.append(f"## Sheet: {sheet_name}\n*(empty sheet)*")
                continue

            # Filter out completely empty rows
            rows = [r for r in rows if any(cell is not None for cell in r)]
            if not rows:
                sections.append(f"## Sheet: {sheet_name}\n*(empty sheet)*")
                continue

            # First non-empty row = header
            header_row = rows[0]
            data_rows  = rows[1:]

            md = _rows_to_markdown(header_row, data_rows)
            sections.append(f"## Sheet: {sheet_name}\n\n{md}")

        wb.close()

        text = "\n\n".join(sections)
        return ParsedDocument(
            filename=name,
            file_type="excel",
            text=text,
            metadata={"sheet_names": sheet_names, "sheet_count": len(sheet_names)},
        )

    except Exception as e:
        return ParsedDocument(
            filename=name,
            file_type="excel",
            text=f"[Excel extraction failed: {e}]",
            metadata={"error": str(e)},
        )


# ── Word Extraction ───────────────────────────────────────────────────────────

def _parse_word(path: Path, name: str) -> ParsedDocument:
    """
    Extract content from a .docx file using python-docx.
    - Heading 1/2/3 → #/##/### Markdown
    - Tables → Markdown table format
    - Paragraphs → plain text
    Preserves document hierarchy so Claude understands structure.
    """
    try:
        import docx
    except ImportError:
        return ParsedDocument(
            filename=name,
            file_type="word",
            text="[Word parsing unavailable — install python-docx: pip install python-docx]",
            metadata={"error": "python-docx not installed"},
        )

    try:
        doc = docx.Document(str(path))
        parts: list[str] = []
        heading_count = 0
        table_count   = 0

        # Walk document body elements in order
        for block in doc.element.body:
            tag = block.tag.split("}")[-1]  # strip namespace

            if tag == "p":
                # Paragraph
                para = docx.text.paragraph.Paragraph(block, doc)
                text = para.text.strip()
                if not text:
                    continue
                style = para.style.name if para.style else ""
                if style.startswith("Heading 1"):
                    parts.append(f"# {text}")
                    heading_count += 1
                elif style.startswith("Heading 2"):
                    parts.append(f"## {text}")
                    heading_count += 1
                elif style.startswith("Heading 3"):
                    parts.append(f"### {text}")
                    heading_count += 1
                else:
                    parts.append(text)

            elif tag == "tbl":
                # Table
                table = docx.table.Table(block, doc)
                table_count += 1
                rows = [[cell.text.strip() for cell in row.cells] for row in table.rows]
                if rows:
                    md = _rows_to_markdown(rows[0], rows[1:])
                    parts.append(f"**[Table {table_count}]**\n\n{md}")

        text = "\n\n".join(parts)
        return ParsedDocument(
            filename=name,
            file_type="word",
            text=text,
            metadata={
                "heading_count": heading_count,
                "table_count":   table_count,
                "paragraph_count": len(doc.paragraphs),
            },
        )

    except Exception as e:
        return ParsedDocument(
            filename=name,
            file_type="word",
            text=f"[Word extraction failed: {e}]",
            metadata={"error": str(e)},
        )


# ── Image Handling ────────────────────────────────────────────────────────────

def _parse_image(path: Path, name: str) -> ParsedDocument:
    """
    Read an image file and apply token-based compression if needed.
    Images skip text parsing and go straight to the vision encoder (Stage 3).
    """
    ext = path.suffix.lower().lstrip(".")
    mime_map = {
        "jpg": "image/jpeg", "jpeg": "image/jpeg",
        "png": "image/png",  "gif": "image/gif",
        "webp": "image/webp", "bmp": "image/bmp",
    }
    mime = mime_map.get(ext, "image/png")

    try:
        raw_bytes = path.read_bytes()
        
        # Claude's Token Budget Algorithm (Python adaptation)
        # 1 token ≈ 8 chars of base64 (Claude's heuristic is base64_length * 0.125)
        # Base64 length is ~1.33x byte length. So tokens ≈ byte_length * 0.166
        MAX_IMAGE_TOKENS = 2000
        estimated_tokens = len(raw_bytes) * 0.166
        
        final_bytes = raw_bytes
        final_mime  = mime

        if estimated_tokens > MAX_IMAGE_TOKENS:
            try:
                from PIL import Image
                img = Image.open(io.BytesIO(raw_bytes))
                if img.mode != "RGB":
                    img = img.convert("RGB")
                
                # Iterative compression to fit budget
                quality = 85
                max_size = 1200
                
                while True:
                    img.thumbnail((max_size, max_size), Image.Resampling.LANCZOS)
                    buf = io.BytesIO()
                    img.save(buf, format="JPEG", quality=quality)
                    compressed = buf.getvalue()
                    
                    new_tokens = len(compressed) * 0.166
                    if new_tokens <= MAX_IMAGE_TOKENS or quality <= 20 or max_size <= 400:
                        final_bytes = compressed
                        final_mime = "image/jpeg"
                        break
                        
                    # Drop quality and size for next iteration
                    quality -= 15
                    max_size = int(max_size * 0.8)
            except Exception:
                pass # If Pillow fails, fallback to raw bytes

        b64  = base64.b64encode(final_bytes).decode()
        size = len(final_bytes)
        vision_block = {
            "type": "image_url",
            "image_url": {
                "url":    f"data:{final_mime};base64,{b64}",
                "detail": "auto",
            },
        }
        return ParsedDocument(
            filename=name,
            file_type="image",
            text="",   # no text — vision model reads it
            images=[vision_block],
            metadata={
                "mime_type":   final_mime,
                "size_bytes":  size,
                "is_vision":   True,
                "compressed":  estimated_tokens > MAX_IMAGE_TOKENS,
            },
        )
    except Exception as e:
        return ParsedDocument(
            filename=name,
            file_type="image",
            text=f"[Image read failed: {e}]",
            metadata={"error": str(e)},
        )


# ── Plain Text ────────────────────────────────────────────────────────────────

def _parse_text(path: Path, name: str) -> ParsedDocument:
    """Read any plain-text file (txt, md, csv, code, etc.)."""
    ext = path.suffix.lower().lstrip(".")
    try:
        text = path.read_text(encoding="utf-8", errors="replace")
        return ParsedDocument(
            filename=name,
            file_type="text",
            text=text,
            metadata={"extension": ext, "size_bytes": path.stat().st_size},
        )
    except Exception as e:
        return ParsedDocument(
            filename=name,
            file_type="text",
            text=f"[Text read failed: {e}]",
            metadata={"error": str(e)},
        )


# ── Markdown table helpers ────────────────────────────────────────────────────

def _table_to_markdown(table: list[list]) -> str:
    """Convert a pdfplumber table (list of lists) to Markdown."""
    if not table:
        return ""
    return _rows_to_markdown(table[0], table[1:])


def _rows_to_markdown(header: list, data_rows: list[list]) -> str:
    """Format header + data rows as a Markdown table."""
    # Sanitize cells
    def _cell(v) -> str:
        if v is None:
            return ""
        return str(v).replace("|", "\\|").replace("\n", " ").strip()

    header_cells = [_cell(c) for c in header]
    if not any(header_cells):
        return ""

    lines = ["| " + " | ".join(header_cells) + " |"]
    lines.append("| " + " | ".join(["---"] * len(header_cells)) + " |")

    for row in data_rows[:500]:  # cap at 500 rows to avoid token explosion
        cells = [_cell(c) for c in row]
        # Pad to header width
        while len(cells) < len(header_cells):
            cells.append("")
        cells = cells[: len(header_cells)]
        lines.append("| " + " | ".join(cells) + " |")

    return "\n".join(lines)
