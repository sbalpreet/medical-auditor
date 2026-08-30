"""
Shared data contracts for the audit pipeline.

Every agent in the graph reads and writes these Pydantic models. Keeping
them centralized means the Extraction Agent, Compliance Agent, Evidence
Agent, etc. all agree on shape without importing each other.

Pydantic models are just classes where every attribute has a declared
type. Pydantic's job is to check, at runtime, that data actually matches
those types (`SomeModel.model_validate(some_dict)` raises if it doesn't).
That's what makes them useful as "contracts" between agents: if the
Extraction Agent hands the Compliance Agent something malformed, we find
out immediately with a clear error, not three steps later as a confusing
bug.
"""
from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field


class Symptom(BaseModel):
    # extra="forbid": reject any key we didn't declare below (see the long
    # comment on ExtractedNote for why this matters more than it looks like it should).
    model_config = ConfigDict(extra="forbid")

    name: str                      # required — every Symptom must at least have a name
    duration: str | None = None    # optional: "None" means "not mentioned in the note"
    severity: str | None = None
    location: str | None = None
    # The remaining five are the rest of the CMS 1997 HPI's eight recognized
    # elements (location/severity/duration above are the other three) --
    # added for the expanded rule set in data/guidelines/compliance_rules_full.csv
    # (rules HPI-001 through HPI-010), see rules_engine.py's HPI element scorer.
    quality: str | None = None             # e.g. "sharp", "dull", "burning"
    timing: str | None = None              # e.g. "intermittent", "constant", "nocturnal"
    context: str | None = None             # e.g. "started while climbing stairs"
    modifying_factors: str | None = None   # e.g. "worse with exertion, relieved by rest"
    associated_symptoms: str | None = None # e.g. "associated with nausea and diaphoresis"


class ExtractedNote(BaseModel):
    """Structured clinical information pulled out of free-text by the Extraction Agent.

    extra="forbid" is load-bearing, not stylistic: every field here is optional,
    so an empty {} is a "valid" note with nothing documented. Without forbidding
    unrecognized keys, a small local model that gets confused on a repair retry
    and echoes back schema metadata ("$defs", "properties", "title", ...) instead
    of actual data would validate fine — Pydantic just ignores unknown keys and
    defaults everything else to empty. That's a silent extraction failure
    dressed up as a legitimate "nothing documented" result. forbid turns it into
    a loud ValidationError instead, which the repair loop can act on.
    """

    model_config = ConfigDict(extra="forbid")

    # Every field below defaults to "empty" (empty list or None) because a real
    # clinical note usually won't mention every category — e.g. a diabetes
    # follow-up note might have zero "symptoms" and that's a legitimate outcome,
    # not a bug. Field(default_factory=list) means "if this key is missing from
    # the JSON, use a fresh empty list" (you can't just write `= []` as a default
    # in Python — all instances would then share the same list object).
    symptoms: list[Symptom] = Field(default_factory=list)
    chief_complaint: str | None = None       # CC-001/002: the stated reason for the encounter, separate from HPI detail
    medical_history: list[str] = Field(default_factory=list)  # PFSH "past history"
    medications: list[str] = Field(default_factory=list)
    diagnoses: list[str] = Field(default_factory=list)
    clinical_reasoning: str | None = None
    investigations: list[str] = Field(default_factory=list)
    treatment_plan: list[str] = Field(default_factory=list)
    follow_up: list[str] = Field(default_factory=list)

    # --- Added for the expanded rule set (data/guidelines/compliance_rules_full.csv,
    # see docs/LEARNING_LOG.md #22). Every field below is optional/empty by
    # default for the same reason as the original eight: a real note won't
    # mention every category, and that's a legitimate "nothing to report
    # here" outcome for rules_engine.py to score, not a bug. ---
    family_history: list[str] = Field(default_factory=list)     # PFSH "family history"
    social_history: list[str] = Field(default_factory=list)     # PFSH "social history" (tobacco/alcohol/occupation/etc.)
    review_of_systems: list[str] = Field(default_factory=list)  # one entry per body system reviewed, e.g. "Cardiovascular: no chest pain or palpitations"
    allergies: list[str] = Field(default_factory=list)          # drug/other allergies, or an explicit "no known allergies"
    risk_factors: list[str] = Field(default_factory=list)       # health risk factors (smoking, obesity, family CAD history, ...)
    examination_findings: list[str] = Field(default_factory=list)  # free-form physical exam findings, one item per finding/system
    vitals: list[str] = Field(default_factory=list)             # e.g. "BP 130/85", "HR 78", "Temp 98.6F"
    lab_results: list[str] = Field(default_factory=list)        # lab values/results reviewed, with the provider's brief interpretation where stated
    imaging_results: list[str] = Field(default_factory=list)    # imaging findings reviewed
    differential_diagnosis: list[str] = Field(default_factory=list)  # conditions considered and being distinguished, when the working diagnosis isn't yet certain
    chronic_condition_status: str | None = None  # e.g. "hypertension well controlled", "diabetes worsening"
    referrals: list[str] = Field(default_factory=list)          # referrals/consultations made, to whom/where
    procedures: list[str] = Field(default_factory=list)         # procedures performed or ordered during the encounter
    return_precautions: str | None = None        # specific symptoms/circumstances that should prompt earlier return
    patient_education: list[str] = Field(default_factory=list)  # education/counseling materials or instructions provided

    # --- Added for the curated v3 rule set (data/guidelines/compliance_rules_active.csv,
    # see docs/LEARNING_LOG.md #23), sourced from Joint Commission / AMA / CMS
    # documentation standards rather than only CMS E/M 1995/1997. ---
    discharge_condition: str | None = None        # patient's condition at discharge/end of encounter (Joint Commission RC.02.04.01)
    informed_consent: str | None = None           # informed consent discussion documented for a procedure (AMA Code of Medical Ethics 2.1.1)
    pain_reassessment: str | None = None          # pain reassessed after an intervention (Joint Commission pain management standards)
    patient_understanding_verified: str | None = None  # e.g. "patient verbalized understanding" / teach-back (Joint Commission PC.02.03.01)
    encounter_modality: str | None = None         # "telehealth", "in-person", "phone", etc. -- if not stated, leave null, don't assume in-person
    telehealth_consent_location: str | None = None  # for telehealth encounters: consent obtained + patient's location (CMS telehealth documentation requirements)


class SectionScore(BaseModel):
    """How completely one documentation section (e.g. "HPI") was filled in."""

    section: str                     # human-readable section name, e.g. "History of Present Illness (HPI)"
    required_fields: list[str]       # what the rule expects to see, e.g. ["name", "duration", "severity", "location"]
    present_fields: list[str]        # which of those were actually found in the note
    completeness: float              # present / required, as a 0.0-1.0 fraction
    weight: float                    # how much this section counts toward the overall score (all weights sum to 1.0)


class ComplianceFinding(BaseModel):
    """One specific thing that's missing from the note, per the rule engine."""

    section: str
    missing_item: str                # human-readable, e.g. "Document symptom severity"
    severity: Literal["low", "medium", "high"]
    guideline_reference: str         # which rule/guideline this comes from (see EvidenceRecord for the Phase 2 upgrade of this)


class EvidenceRecord(BaseModel):
    """
    Phase 2: RAG grounding for one finding.

    Where ComplianceFinding.guideline_reference is just a hardcoded citation
    string written by whoever authored the rule, this is the Evidence Agent's
    output: it actually searched a guideline text corpus and retrieved the
    passage that best supports the finding, plus a similarity score saying
    how confident that match is. This is what turns "we claim this is a rule"
    into "here is the actual guideline text, and here's how sure we are it's
    relevant" — the grounding step that reduces hallucinated justifications.
    """

    finding: str                     # which ComplianceFinding.missing_item this evidence is for
    retrieved_passage: str           # the actual guideline text that was retrieved
    source: str                      # which guideline document the passage came from
    similarity: float                # cosine similarity 0.0-1.0 between the finding and the passage (higher = more confident match)


class ConsistencyFinding(BaseModel):
    """
    Phase 3: one contradiction the Consistency Agent found between two
    parts of the SAME note (e.g. history says one thing, assessment says
    another).

    Unlike every other "finding" type in this file, this one comes from a
    genuine LLM judgment call, not a deterministic check -- see
    src/agents/consistency_agent.py for why "does A contradict B" can't be
    reduced to a presence/absence rule the way compliance can. Both quote
    fields are required to be exact substrings of the original note (the
    prompt enforces this) specifically so a human reviewer can verify the
    claim against the source text in one glance, instead of trusting the
    model's paraphrase.
    """

    model_config = ConfigDict(extra="forbid")

    statement_a: str                 # exact quote from the note
    statement_b: str                 # exact quote from the note that appears to contradict statement_a
    explanation: str                 # why these two statements don't fit together
    severity: Literal["low", "medium", "high"]


class ConsistencyCheckResult(BaseModel):
    """Top-level shape the Consistency Agent's LLM call must return. A bare
    JSON list at the top level is awkward to validate/repair with the same
    call_structured() helper used everywhere else, so we always wrap lists
    in a one-field object like this."""

    model_config = ConfigDict(extra="forbid")

    contradictions: list[ConsistencyFinding] = Field(default_factory=list)


class AuditReport(BaseModel):
    """The final output of the whole pipeline — one of these per audited note."""

    note_id: str
    raw_note: str
    extracted: ExtractedNote
    section_scores: list[SectionScore]
    documentation_completeness: float   # "C" in the scoring formula
    evidence: list[EvidenceRecord] = Field(default_factory=list)  # Phase 2: RAG evidence per finding
    evidence_quality: float | None = None                          # "E" in the scoring formula (None until Phase 2's Evidence Agent runs)
    consistency_findings: list[ConsistencyFinding] = Field(default_factory=list)  # Phase 3: contradictions found
    critic_notes: list[str] = Field(default_factory=list)          # Phase 3: why the Critic Agent overrode the risk level, if it did
    ml_predicted_risk: Literal["LOW", "MEDIUM", "HIGH"] | None = None  # Phase 4: supplementary ML prediction, None if no model trained yet
    ml_risk_confidence: float | None = None                            # Phase 4: the ML model's own probability for its predicted class
    ml_risk_note: str | None = None                                     # Phase 4: which model, trained on what, and the synthetic-data caveat
    compliance_score: float             # final weighted score, 0-100
    risk_level: Literal["LOW", "MEDIUM", "HIGH"]
    findings: list[ComplianceFinding]
    recommendations: list[str]
    scoring_note: str                   # transparency: exactly what the score formula currently includes/simplifies
    narrative_summary: str | None = None  # LLM phrasing of the (already-decided) findings
    human_review_required: bool = False      # Phase 5: computed by src/agents/triage.py
    human_review_reasons: list[str] = Field(default_factory=list)  # Phase 5: WHY it was flagged, so a reviewer knows what to look at first
    ingestion_method: str = "plain_text"     # Phase 5: how raw_note was obtained -- see src/ingestion.py's IngestResult.method
    ocr_used: bool = False                   # Phase 5: True if any part of raw_note came from OCR, not a clean digital source
    likely_not_clinical_document: bool = False  # Phase 5: deterministic check (rules_engine.is_extraction_empty) -- extraction found nothing clinical at all
    document_validity_note: str | None = None   # Phase 5: human-readable explanation when likely_not_clinical_document is True


class FeedbackRecord(BaseModel):
    """
    Phase 5: one human reviewer's correction/confirmation of one specific
    thing the pipeline decided. This is the raw material that eventually
    replaces src/ml/dataset.py's synthetic training labels with real ones
    -- see ml/dataset.py's module docstring for why that swap matters and
    exactly what stays the same when it happens (everything downstream of
    the feature vector, none of it).

    Deliberately narrow and specific ("this ONE finding was a false
    positive") rather than one big "was this audit good?" rating --
    specific feedback is what actually lets you recalibrate a specific
    rule's weight or a specific escalation threshold later. A single
    thumbs-up/down per audit would tell you THAT something was wrong, not
    WHAT, which isn't enough to act on.
    """

    model_config = ConfigDict(extra="forbid")

    note_id: str
    target_type: Literal["compliance_finding", "consistency_finding", "risk_level", "ml_risk"]
    target_description: str          # human-readable identifier of what's being reviewed, e.g. the finding's missing_item text
    original_value: str              # what the system said (e.g. "HIGH", or a missing_item string)
    verdict: Literal["confirmed", "false_positive", "corrected"]
    corrected_value: str | None = None  # only set when verdict == "corrected"
    reviewer_notes: str | None = None
    reviewed_at: str                 # ISO timestamp, set by the caller (feedback_storage.save)
