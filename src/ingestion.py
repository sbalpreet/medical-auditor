"""
Document ingestion (Phase 5+): turns an uploaded file -- .txt, .pdf, .png/
.jpg, or .docx -- into the plain-text string every agent downstream
already expects. This is the ONE new thing this layer adds; nothing about
the Extraction/Compliance/Evidence/Consistency/Critic/ML/Report/Triage
pipeline changes, because it was always designed around "a string of note
text," not "a specific file format" (see run_audit(note_id, raw_note) in
graph.py). Ingestion's only job is producing that string honestly.

Routing is deterministic, by file extension and (for PDFs) by whether the
file actually contains extractable text -- no LLM judgment call about
"how should I read this file," on the same reasoning as every other
deterministic decision in this project: file-format handling has a
checkable right answer, so there's no reason to spend an LLM call on it.

Scope, deliberately: typed/printed documents only (scanned printouts,
PDF exports, screenshots of typed text). Handwriting recognition is a
genuinely different, much harder problem -- free-form clinical
handwriting OCR is unreliable even with commercial tools, and silently
feeding garbled OCR text into the Extraction Agent would look like a
normal audit while actually auditing noise. `ocr_used` on the result is
surfaced by the API/dashboard specifically so a reviewer knows when text
came from a (typed-document) OCR pass rather than a clean digital source,
rather than presenting both as equally trustworthy.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pypdf
import pytesseract
from docx import Document as DocxDocument
from pdf2image import convert_from_path
from PIL import Image

from src.config import POPPLER_PATH, TESSERACT_CMD

pytesseract.pytesseract.tesseract_cmd = TESSERACT_CMD

SUPPORTED_EXTENSIONS = {".txt", ".pdf", ".png", ".jpg", ".jpeg", ".docx"}

# A native-text PDF page with real content easily clears this many
# characters. Below it, pypdf almost certainly found nothing (a scanned/
# image-only page) rather than a genuinely near-empty page -- worth a
# generous threshold since falling back to OCR on a page that already had
# usable text just costs time, while NOT falling back on a scanned page
# loses the content entirely.
MIN_NATIVE_TEXT_CHARS = 40


class IngestionError(Exception):
    """Raised for an unsupported file type or a file that yields no usable text at all."""


@dataclass
class IngestResult:
    text: str
    method: str  # "plain_text" | "native_pdf_text" | "ocr_pdf" | "ocr_image" | "docx"
    ocr_used: bool


def _extract_pdf(path: Path) -> IngestResult:
    reader = pypdf.PdfReader(str(path))
    native_text = "\n".join(page.extract_text() or "" for page in reader.pages).strip()
    if len(native_text) >= MIN_NATIVE_TEXT_CHARS:
        return IngestResult(text=native_text, method="native_pdf_text", ocr_used=False)

    # Scanned/image-based PDF: render each page to an image, OCR each one.
    pages = convert_from_path(str(path), poppler_path=POPPLER_PATH)
    ocr_text = "\n".join(pytesseract.image_to_string(page) for page in pages).strip()
    if not ocr_text:
        raise IngestionError(f"No extractable or OCR-able text found in {path.name}.")
    return IngestResult(text=ocr_text, method="ocr_pdf", ocr_used=True)


def _extract_image(path: Path) -> IngestResult:
    text = pytesseract.image_to_string(Image.open(path)).strip()
    if not text:
        raise IngestionError(f"OCR found no text in {path.name}.")
    return IngestResult(text=text, method="ocr_image", ocr_used=True)


def _extract_docx(path: Path) -> IngestResult:
    doc = DocxDocument(str(path))
    text = "\n".join(p.text for p in doc.paragraphs if p.text.strip()).strip()
    if not text:
        raise IngestionError(f"No text found in {path.name}.")
    return IngestResult(text=text, method="docx", ocr_used=False)


def ingest_file(path: str | Path) -> IngestResult:
    """Read any supported file and return its plain text plus how it was obtained."""
    path = Path(path)
    ext = path.suffix.lower()

    if ext == ".txt":
        text = path.read_text(encoding="utf-8").strip()
        if not text:
            raise IngestionError(f"{path.name} is empty.")
        return IngestResult(text=text, method="plain_text", ocr_used=False)

    if ext == ".pdf":
        return _extract_pdf(path)

    if ext in (".png", ".jpg", ".jpeg"):
        return _extract_image(path)

    if ext == ".docx":
        return _extract_docx(path)

    raise IngestionError(
        f"Unsupported file type {ext!r}. Supported: {sorted(SUPPORTED_EXTENSIONS)}."
    )
