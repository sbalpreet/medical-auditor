"""
SLO scorecard (Phase 6, docs/LEARNING_LOG.md #22): checks this project's
actual measured behavior against the ~12 rows in compliance_rules_full.csv
that aren't clinical documentation rules at all -- they're this project's
OWN target spec (guideline_source == "Medical Record Auditor Project
Workplan"), e.g. "audit generation time must be less than 30 seconds,"
"hallucination rate must be less than 10%."

Why this is a separate script, not part of rules_engine.py: those rows
describe system behavior, not note content -- rules_engine.evaluate()
takes an ExtractedNote and has no way to know how long the request took
or what DeepEval said about faithfulness. This script pulls real numbers
from storage/audits.jsonl (and, where nothing real is measured yet, says
so honestly) and reports pass/fail against each stated target -- some of
which the system does NOT currently meet. That's the point of measuring:
a scorecard that only reports passes isn't a scorecard.

Usage: python -m scripts.slo_scorecard
"""
from __future__ import annotations

import json
import statistics
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import storage
from src.graph import run_audit

METRICS_PATH = Path(__file__).resolve().parent.parent / "models" / "deepeval_results.json"


def _measure_one_audit_latency() -> float:
    """AUDIT-007/AUDIT-010 are about per-audit and per-API-call latency --
    the only way to measure that honestly is to actually time a real run,
    not estimate it. Uses a short, fixed note so this doesn't become its
    own multi-minute cost every time the scorecard runs."""
    note = ("Patient reports mild sore throat for 1 day. No fever. Physical exam: pharynx mildly "
            "erythematous, no exudate. Assessment: viral pharyngitis. Plan: supportive care, "
            "rest and fluids. Follow-up in 1 week if not improving.")
    start = time.monotonic()
    run_audit("slo_latency_probe", note)
    return time.monotonic() - start


def main() -> None:
    reports = storage.load_all()
    human_review_rate = (sum(1 for r in reports if r.human_review_required) / len(reports)) if reports else None
    findings_with_citation = sum(1 for r in reports for f in r.findings if f.guideline_reference)
    total_findings = sum(len(r.findings) for r in reports)
    evidence_citation_rate = (findings_with_citation / total_findings) if total_findings else None

    print("Measuring one real audit's latency (AUDIT-007/AUDIT-010) -- this takes a while on local Ollama...")
    latency_seconds = _measure_one_audit_latency()

    deepeval_note = "Not run in this session -- run `python -m scripts.run_deepeval` first for AUDIT-005/AUDIT-006."
    if METRICS_PATH.exists():
        deepeval_note = f"See {METRICS_PATH} for the last DeepEval run's results."

    rows = [
        ("AUDIT-004", "Compliance detection rate > 85% of known missing fields", "NOT MEASURED",
         "Requires a labeled test set with KNOWN missing fields to check detection rate against -- doesn't exist yet (needs real reviewer feedback, see storage/feedback.jsonl)."),
        ("AUDIT-005", "Hallucination rate < 10%", "SEE DEEPEVAL", deepeval_note),
        ("AUDIT-006", "Evidence relevance score > 80%", "SEE DEEPEVAL", deepeval_note),
        ("AUDIT-007", "Audit generation time < 30 seconds", "FAIL" if latency_seconds >= 30 else "PASS",
         f"Measured {latency_seconds:.1f}s for one real audit just now, on local Ollama (llama3.2:3b) on this project's dev hardware (4GB GTX 1650, see LEARNING_LOG.md #14). This is the single clearest gap against the stated spec."),
        ("AUDIT-008/009", f"Human review trigger rate < 20% (confidence-based routing)",
         "N/A -- FAIL vs. threshold" if human_review_rate is None else (f"{'PASS' if human_review_rate < 0.20 else 'FAIL'} ({human_review_rate*100:.0f}%)"),
         "Note: this project's triage.needs_review() flags on risk_level/contradictions/rule-ML disagreement, not a numeric 'AI confidence' score -- AUDIT-008's literal wording ('confidence below 80%') isn't what's implemented. Rate shown is against the actual flagging logic, as the closest real proxy." if reports else "No audits in storage/audits.jsonl yet -- run scripts/seed_dashboard.py first."),
        ("AUDIT-010", "API response time for POST /audit < 5 seconds", "FAIL" if latency_seconds >= 5 else "PASS",
         f"Same {latency_seconds:.1f}s measurement as AUDIT-007 -- a local 3B model on this hardware cannot meet a 5s target; this would need a hosted API (LLM_PROVIDER=gemini) and/or async/streaming to have a chance."),
        ("DQ-006", "Every finding cites a specific guideline source/section", "N/A" if evidence_citation_rate is None else f"{'PASS' if evidence_citation_rate == 1.0 else 'FAIL'} ({evidence_citation_rate*100:.0f}%)",
         "Every ComplianceFinding.guideline_reference is populated by construction (rules_engine.py always sets it from the CSV row) -- this one is trivially true given the pipeline's own design, not something the audit history needed to confirm." if evidence_citation_rate is not None else "No audits in storage/audits.jsonl yet."),
    ]

    print()
    print(f"{'Rule':<14}{'Target':<58}{'Result'}")
    print("-" * 110)
    for rule_id, target, result, note in rows:
        print(f"{rule_id:<14}{target:<58}{result}")
        print(f"    {note}")
    print()
    print(f"({len(reports)} audits in storage/audits.jsonl at time of this run)")


if __name__ == "__main__":
    main()
