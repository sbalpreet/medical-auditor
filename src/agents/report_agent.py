"""
Audit Report Agent (Phase 3).

Final assembly step: takes everything every other agent produced and
turns it into one AuditReport. The scoring formula:

    compliance_score = 0.4*C + 0.4*G + 0.2*E

  C = documentation_completeness  -- from rules_engine.evaluate() (Extraction + rules)
  G = guideline_compliance        -- still derived from the same rule set as C
                                      for now (see PHASE_2_SCORING_NOTE below)
  E = evidence_quality            -- from evidence_agent.verify(), the average
                                      retrieval-confidence across all findings

risk_level and critic_notes are NOT computed here -- they're handed in
already-decided, because they come from critic_agent.decide(), called by
graph.py's critic_node (a separate step in the pipeline, upstream of this
one). This module used to call critic_agent.decide() itself too, which
meant the decision was being made twice (once in the graph's critic node,
once again here) -- redundant, and a source of subtle bugs if the two
call sites' inputs ever drifted apart. One decision, one place: the graph
node decides, this module only assembles the final report around that
decision.

Everything in this module is plain arithmetic, function calls, and string
formatting except the one `narrate()` call at the very end, which only
writes prose about numbers/findings that are already final by the time
it's called. No decision is made inside this module by an LLM.
"""
from __future__ import annotations

from src.agents import triage
from src.agents.compliance_agent import narrate
from src.rules_engine import compliance_score_from, is_extraction_empty, recommendations_for
from src.schemas import (
    AuditReport,
    ComplianceFinding,
    ConsistencyFinding,
    EvidenceRecord,
    ExtractedNote,
    SectionScore,
)

PHASE_2_SCORING_NOTE = (
    "compliance_score = 0.4*C + 0.4*G + 0.2*E. "
    "C (documentation completeness) and G (guideline compliance) are still "
    "derived from the same deterministic rule set (data/guidelines/documentation_rules.json) "
    "-- there isn't yet an independent guideline-compliance check separate from "
    "the completeness check. E (evidence quality) is the average retrieval-confidence "
    "(cosine similarity) between each finding and its best-matching passage in "
    "data/guidelines/corpus.json, computed by the Evidence Agent. "
    "risk_level starts from a threshold on compliance_score, then can be escalated "
    "(never de-escalated) by the Critic Agent if the Consistency Agent found a "
    "contradiction -- see critic_notes below if that happened. "
    "Risk thresholds remain provisional defaults, not clinically validated."
)


def build_report(
    note_id: str,
    raw_note: str,
    extracted: ExtractedNote,
    section_scores: list[SectionScore],
    findings: list[ComplianceFinding],
    documentation_completeness: float,
    evidence: list[EvidenceRecord],
    evidence_quality: float,
    consistency_findings: list[ConsistencyFinding],
    risk_level: str,
    critic_notes: list[str],
    ml_predicted_risk: str | None = None,
    ml_risk_confidence: float | None = None,
    ml_risk_note: str | None = None,
    with_narrative: bool = True,
    ingestion_method: str = "plain_text",
    ocr_used: bool = False,
) -> AuditReport:
    compliance_score = compliance_score_from(documentation_completeness, evidence_quality)
    recommendations = recommendations_for(findings)
    human_review_required, human_review_reasons = triage.needs_review(
        risk_level, critic_notes, consistency_findings, ml_predicted_risk
    )

    # Deterministic content check, not a file-format check (a scanned PDF full
    # of real clinical text is fine; a text file with no clinical content
    # in it isn't) -- see is_extraction_empty()'s docstring.
    likely_not_clinical_document = is_extraction_empty(extracted)
    document_validity_note = (
        "The extracted structure is completely empty (no symptoms, history, "
        "medications, diagnoses, reasoning, investigations, plan, or follow-up "
        "were found). This document may not be a clinical note -- the "
        "findings/score below are not meaningful if so."
        if likely_not_clinical_document
        else None
    )

    narrative_summary = narrate(compliance_score, risk_level, findings) if with_narrative else None

    return AuditReport(
        note_id=note_id,
        raw_note=raw_note,
        extracted=extracted,
        section_scores=section_scores,
        documentation_completeness=documentation_completeness,
        evidence=evidence,
        evidence_quality=evidence_quality,
        consistency_findings=consistency_findings,
        critic_notes=critic_notes,
        ml_predicted_risk=ml_predicted_risk,
        ml_risk_confidence=ml_risk_confidence,
        ml_risk_note=ml_risk_note,
        compliance_score=compliance_score,
        risk_level=risk_level,
        findings=findings,
        recommendations=recommendations,
        scoring_note=PHASE_2_SCORING_NOTE,
        narrative_summary=narrative_summary,
        human_review_required=human_review_required,
        human_review_reasons=human_review_reasons,
        ingestion_method=ingestion_method,
        ocr_used=ocr_used,
        likely_not_clinical_document=likely_not_clinical_document,
        document_validity_note=document_validity_note,
    )
