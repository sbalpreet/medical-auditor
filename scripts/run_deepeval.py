"""
Runs the DeepEval metrics (src/evaluation/metrics.py) against every
finding in storage/audits.jsonl, and prints a summary.

Each call to evaluate_evidence()/evaluate_consistency_finding() is itself
an LLM call (a GEval judge call) -- on this project's local hardware, that
means this script inherits the same latency/reliability characteristics
as the rest of the pipeline (see docs/LEARNING_LOG.md §14). Run it after
seeding some audits (scripts/seed_dashboard.py), and expect it to take
roughly as long as one LLM call per finding + per consistency finding.

Usage:  python -m scripts.run_deepeval [--limit N]
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import storage  # noqa: E402
from src.evaluation.metrics import evaluate_consistency_finding, evaluate_evidence  # noqa: E402

RESULTS_PATH = Path(__file__).resolve().parent.parent / "models" / "deepeval_results.json"


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--limit", type=int, default=None, help="Max findings/contradictions to evaluate (per category)")
    args = parser.parse_args()

    reports = storage.load_all()
    if not reports:
        print("No audits in storage/audits.jsonl yet -- run scripts/seed_dashboard.py first.")
        return

    evidence_results = []
    consistency_results = []

    evidence_pairs = [
        (r.note_id, f, e)
        for r in reports
        for f in r.findings
        for e in r.evidence
        if e.finding == f.missing_item
    ]
    if args.limit:
        evidence_pairs = evidence_pairs[: args.limit]

    print(f"Evaluating {len(evidence_pairs)} evidence pairs (Evidence Faithfulness)...")
    for note_id, finding, evidence in evidence_pairs:
        metric = evaluate_evidence(finding, evidence)
        evidence_results.append({
            "note_id": note_id, "finding": finding.missing_item,
            "score": metric.score, "passed": metric.is_successful(), "reason": metric.reason,
        })
        print(f"  [{note_id}] {finding.missing_item[:50]!r:53} score={metric.score:.2f} "
              f"{'PASS' if metric.is_successful() else 'FAIL'}")

    consistency_pairs = [(r.note_id, cf) for r in reports for cf in r.consistency_findings]
    if args.limit:
        consistency_pairs = consistency_pairs[: args.limit]

    print(f"\nEvaluating {len(consistency_pairs)} consistency findings (Consistency Validity)...")
    for note_id, finding in consistency_pairs:
        metric = evaluate_consistency_finding(finding)
        consistency_results.append({
            "note_id": note_id, "explanation": finding.explanation,
            "score": metric.score, "passed": metric.is_successful(), "reason": metric.reason,
        })
        print(f"  [{note_id}] {finding.explanation[:50]!r:53} score={metric.score:.2f} "
              f"{'VALID' if metric.is_successful() else 'INVALID (likely false positive)'}")

    summary = {
        "evidence_faithfulness": {
            "n": len(evidence_results),
            "pass_rate": sum(r["passed"] for r in evidence_results) / len(evidence_results) if evidence_results else None,
            "results": evidence_results,
        },
        "consistency_validity": {
            "n": len(consistency_results),
            "pass_rate": sum(r["passed"] for r in consistency_results) / len(consistency_results) if consistency_results else None,
            "results": consistency_results,
        },
    }
    RESULTS_PATH.parent.mkdir(exist_ok=True)
    RESULTS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print(f"\nEvidence faithfulness pass rate: {summary['evidence_faithfulness']['pass_rate']}")
    print(f"Consistency validity pass rate: {summary['consistency_validity']['pass_rate']}")
    print(f"Full results written to {RESULTS_PATH}")


if __name__ == "__main__":
    main()
