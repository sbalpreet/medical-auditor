"""
FastAPI backend. Run with:  uvicorn src.api:app --reload

Kept thin on purpose: this file only does HTTP plumbing (parse request,
call the graph, persist, return). All actual logic lives in src/graph.py
and src/agents/*.py so it stays testable without spinning up a server.
"""
from __future__ import annotations

import tempfile
import uuid
from pathlib import Path

from fastapi import FastAPI, File, HTTPException, UploadFile
from pydantic import BaseModel

from src import storage
from src.graph import run_audit
from src.ingestion import SUPPORTED_EXTENSIONS, IngestionError, ingest_file
from src.schemas import AuditReport

app = FastAPI(title="Medical Record Auditor", version="0.1.0")


class AuditRequest(BaseModel):
    note_text: str
    note_id: str | None = None


@app.post("/audit", response_model=AuditReport)
def audit_note(request: AuditRequest) -> AuditReport:
    note_id = request.note_id or str(uuid.uuid4())[:8]
    result = run_audit(note_id, request.note_text)

    if result.get("error"):
        raise HTTPException(status_code=422, detail=result["error"])

    report = result["report"]
    storage.save(report)
    return report


@app.post("/audit/upload", response_model=AuditReport)
def audit_upload(file: UploadFile = File(...)) -> AuditReport:
    """
    Same pipeline as /audit, for a file instead of raw text -- .txt, .pdf
    (native-text or scanned), .png/.jpg (OCR), or .docx. See
    src/ingestion.py for how each format is turned into plain text; this
    endpoint is deliberately thin, same reasoning as /audit above -- it
    only does the HTTP/file plumbing, then hands off to the same
    run_audit() every other entry point uses.
    """
    ext = Path(file.filename or "").suffix.lower()
    if ext not in SUPPORTED_EXTENSIONS:
        raise HTTPException(status_code=422, detail=f"Unsupported file type {ext!r}. Supported: {sorted(SUPPORTED_EXTENSIONS)}.")

    # Ingestion functions (pypdf/pytesseract/python-docx) all need a real
    # file path, not an in-memory stream -- write the upload to a temp file,
    # ingest it, then delete it. The extracted TEXT is what gets audited and
    # persisted, never the uploaded file itself.
    with tempfile.NamedTemporaryFile(suffix=ext, delete=False) as tmp:
        tmp.write(file.file.read())
        tmp_path = Path(tmp.name)

    try:
        ingested = ingest_file(tmp_path)
    except IngestionError as e:
        raise HTTPException(status_code=422, detail=str(e)) from e
    finally:
        tmp_path.unlink(missing_ok=True)

    note_id = str(uuid.uuid4())[:8]
    result = run_audit(note_id, ingested.text, ingestion_method=ingested.method, ocr_used=ingested.ocr_used)

    if result.get("error"):
        raise HTTPException(status_code=422, detail=result["error"])

    report = result["report"]
    storage.save(report)
    return report


@app.get("/audits", response_model=list[AuditReport])
def list_audits() -> list[AuditReport]:
    return storage.load_all()


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}
