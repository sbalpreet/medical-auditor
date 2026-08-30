"""
One-off resumption helper: audits only the sample notes NOT already in
storage/audits.jsonl, so a previously-interrupted seed_dashboard.py run
(see docs/LEARNING_LOG.md #20 -- background dev processes on this machine
have died mid-run more than once) doesn't have to redo already-completed
work. Not a general-purpose script -- once a full run completes cleanly,
scripts/seed_dashboard.py is the normal way to reseed from scratch.
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import storage
from src.graph import run_audit

SAMPLE_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_notes"


def main() -> None:
    already_done = {r.note_id for r in storage.load_all()}
    note_files = sorted(SAMPLE_DIR.glob("*.txt"))
    remaining = [p for p in note_files if p.stem not in already_done]
    print(f"{len(already_done)} already audited, {len(remaining)} remaining")

    for path in remaining:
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
