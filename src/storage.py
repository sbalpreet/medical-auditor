"""
Flat-file audit log used by the analytics dashboard.

A JSONL file (one AuditReport per line) is enough for Phase 1 and is
trivial to load into pandas. Swap for SQLite/Postgres once the volume or
the need for concurrent writers grows — the read/write functions here are
the only place that would need to change.
"""
from __future__ import annotations

import json
from pathlib import Path

from src.schemas import AuditReport

STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
AUDITS_FILE = STORAGE_DIR / "audits.jsonl"


def save(report: AuditReport) -> None:
    STORAGE_DIR.mkdir(exist_ok=True)
    with AUDITS_FILE.open("a", encoding="utf-8") as f:
        f.write(report.model_dump_json() + "\n")


def load_all() -> list[AuditReport]:
    if not AUDITS_FILE.exists():
        return []
    reports = []
    with AUDITS_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                reports.append(AuditReport.model_validate(json.loads(line)))
    return reports
