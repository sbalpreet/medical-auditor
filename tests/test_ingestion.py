"""
Tests for src/ingestion.py (Phase 5+ document upload). No LLM calls, same
reasoning as test_pipeline.py -- but unlike that file, these DO depend on
two external system binaries (Tesseract OCR, poppler) that aren't Python
packages and might not be installed on every machine this runs on. Tests
that need OCR are skipped, not failed, when those binaries aren't found --
a missing optional system dependency isn't the same kind of failure as a
broken assertion, and shouldn't block the rest of the suite (which has no
such dependency) from running cleanly elsewhere.
"""
import shutil
import sys
import tempfile
from pathlib import Path

import pytest
from docx import Document
from PIL import Image, ImageDraw

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.config import TESSERACT_CMD
from src.ingestion import IngestionError, ingest_file
from src.rules_engine import is_extraction_empty
from src.schemas import ExtractedNote

requires_tesseract = pytest.mark.skipif(
    not Path(TESSERACT_CMD).exists(), reason="Tesseract OCR not installed at TESSERACT_CMD"
)


def _write_tmp(suffix: str, write_fn) -> Path:
    path = Path(tempfile.mktemp(suffix=suffix))
    write_fn(path)
    return path


def test_plain_text_file_passes_through_unchanged():
    path = _write_tmp(".txt", lambda p: p.write_text("Patient reports chest pain.", encoding="utf-8"))
    try:
        result = ingest_file(path)
        assert result.method == "plain_text"
        assert result.ocr_used is False
        assert result.text == "Patient reports chest pain."
    finally:
        path.unlink()


def test_empty_text_file_raises():
    path = _write_tmp(".txt", lambda p: p.write_text("   ", encoding="utf-8"))
    try:
        with pytest.raises(IngestionError):
            ingest_file(path)
    finally:
        path.unlink()


def test_docx_extraction():
    def write(p: Path) -> None:
        doc = Document()
        doc.add_paragraph("Patient reports chest pain for 2 days.")
        doc.add_paragraph("Assessment: likely angina.")
        doc.save(str(p))

    path = _write_tmp(".docx", write)
    try:
        result = ingest_file(path)
        assert result.method == "docx"
        assert result.ocr_used is False
        assert "chest pain" in result.text
        assert "angina" in result.text
    finally:
        path.unlink()


def test_unsupported_extension_raises():
    path = _write_tmp(".xyz", lambda p: p.write_text("data", encoding="utf-8"))
    try:
        with pytest.raises(IngestionError):
            ingest_file(path)
    finally:
        path.unlink()


@requires_tesseract
def test_image_ocr_extracts_typed_text():
    def write(p: Path) -> None:
        img = Image.new("RGB", (700, 100), color="white")
        d = ImageDraw.Draw(img)
        d.text((10, 10), "Patient reports chest pain for two days.", fill="black")
        img.save(str(p))

    path = _write_tmp(".png", write)
    try:
        result = ingest_file(path)
        assert result.method == "ocr_image"
        assert result.ocr_used is True
        # OCR on rendered text isn't pixel-perfect (spacing/kerning artifacts
        # are normal -- see docs/LEARNING_LOG.md #21) -- check for the
        # distinctive words landing somewhere in the output, not exact equality.
        assert "chest" in result.text.lower()
        assert "pain" in result.text.lower()
    finally:
        path.unlink()


def test_is_extraction_empty_true_for_blank_note():
    assert is_extraction_empty(ExtractedNote()) is True


def test_is_extraction_empty_false_when_anything_present():
    assert is_extraction_empty(ExtractedNote(diagnoses=["angina"])) is False
    assert is_extraction_empty(ExtractedNote(clinical_reasoning="  ")) is True  # whitespace-only doesn't count
    assert is_extraction_empty(ExtractedNote(clinical_reasoning="ACS suspected")) is False
