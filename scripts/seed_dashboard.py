"""
Run every sample note through the full pipeline once and persist the
reports, so the Streamlit analytics dashboard has data to show.

Usage:  python -m scripts.seed_dashboard
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import storage
from src.graph import run_audit

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_notes"


def main() -> None:
    note_files = sorted(SAMPLE_DIR.glob("*.txt"))
    if not note_files:
        print(f"No sample notes found in {SAMPLE_DIR}")
        return

    for path in note_files:
        note_id = path.stem
        text = path.read_text(encoding="utf-8")
        print(f"Auditing {note_id} ...", end=" ", flush=True)
        result = run_audit(note_id, text)
        if result.get("error"):
            print(f"FAILED: {result['error']}")
            continue
        report = result["report"]
        storage.save(report)
        print(f"score={report.compliance_score} risk={report.risk_level}")

    print(f"\nDone. Reports appended to {storage.AUDITS_FILE}")


if __name__ == "__main__":
    main()
