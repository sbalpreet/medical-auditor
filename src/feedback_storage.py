"""
Flat-file feedback log (Phase 5) -- same JSONL pattern as storage.py, for
the same reasons: trivial to append, trivial to load into pandas, and
this project's feedback volume during development doesn't come close to
justifying a real database yet. See storage.py's docstring for when that
calculus would change.

This file is the other half of the human-in-the-loop loop: storage.py
records what the SYSTEM decided; this records what a HUMAN REVIEWER said
about those decisions. Keeping them as two separate files (rather than
one, with feedback bolted onto AuditReport) matters because they have
different write patterns -- one audit is written once, by the pipeline;
one audit can accumulate MULTIPLE feedback records over time, written by
different reviewers, at different times, as review happens.
"""
from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path

from src.schemas import FeedbackRecord

STORAGE_DIR = Path(__file__).resolve().parent.parent / "storage"
FEEDBACK_FILE = STORAGE_DIR / "feedback.jsonl"


def save(
    note_id: str,
    target_type: str,
    target_description: str,
    original_value: str,
    verdict: str,
    corrected_value: str | None = None,
    reviewer_notes: str | None = None,
) -> FeedbackRecord:
    record = FeedbackRecord(
        note_id=note_id,
        target_type=target_type,
        target_description=target_description,
        original_value=original_value,
        verdict=verdict,
        corrected_value=corrected_value,
        reviewer_notes=reviewer_notes,
        reviewed_at=datetime.now(timezone.utc).isoformat(),
    )
    STORAGE_DIR.mkdir(exist_ok=True)
    with FEEDBACK_FILE.open("a", encoding="utf-8") as f:
        f.write(record.model_dump_json() + "\n")
    return record


def load_all() -> list[FeedbackRecord]:
    if not FEEDBACK_FILE.exists():
        return []
    records = []
    with FEEDBACK_FILE.open("r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if line:
                records.append(FeedbackRecord.model_validate(json.loads(line)))
    return records


def load_for_note(note_id: str) -> list[FeedbackRecord]:
    return [r for r in load_all() if r.note_id == note_id]
