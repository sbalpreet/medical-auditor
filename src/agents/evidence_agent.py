"""
Evidence Agent (Phase 2).

Job: for every compliance finding the rule engine produced (e.g. "Document
symptom severity"), retrieve the guideline passage that actually supports
it, plus a confidence score for that match. No LLM call happens in this
agent at all — it's pure vector search (see embeddings.py). That's
deliberate, same reasoning as the rule engine: grounding evidence is a
retrieval problem with a checkable right answer ("which stored passage is
most similar"), not a judgment call, so there's no reason to spend an LLM
call — or introduce LLM unreliability — on it.

This directly upgrades ComplianceFinding.guideline_reference (a hardcoded
string written by whoever authored the rule — see documentation_rules.json)
into something actually retrieved from a guideline text corpus at run time.
"""
from __future__ import annotations

from src.embeddings import get_corpus
from src.schemas import ComplianceFinding, EvidenceRecord


def verify(findings: list[ComplianceFinding]) -> tuple[list[EvidenceRecord], float]:
    """
    Returns (evidence_records, evidence_quality).

    evidence_quality is "E" in the scoring formula: the average top-1
    similarity across all findings, 0.0-1.0. Low average similarity is a
    useful signal on its own — it means the rule engine flagged something
    that the guideline corpus doesn't actually have a strong match for,
    which could mean the corpus is missing a document, or the rule's
    wording has drifted from the guideline's wording.

    If there are no findings (the note is fully compliant), there's
    nothing to ground, so evidence_quality defaults to 1.0 by convention —
    "no unsupported claims" is vacuously true.
    """
    if not findings:
        return [], 1.0

    corpus = get_corpus()
    records: list[EvidenceRecord] = []

    for finding in findings:
        # top_k=1: we only need the single best-matching passage per finding.
        # A richer version could return top_k=3 and let a Critic agent pick,
        # but with a 10-passage corpus, the single best match is already
        # the whole point — there's no ambiguity worth surfacing yet.
        top_match = corpus.search(finding.missing_item, top_k=1)[0]
        records.append(EvidenceRecord(
            finding=finding.missing_item,
            retrieved_passage=top_match["text"],
            source=top_match["source"],
            similarity=round(top_match["similarity"], 4),
        ))

    evidence_quality = sum(r.similarity for r in records) / len(records)
    return records, round(evidence_quality, 4)
