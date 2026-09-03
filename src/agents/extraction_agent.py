"""
Clinical Extraction Agent.

Job: turn free-text clinical note -> structured ExtractedNote JSON.
Nothing else. It does NOT decide compliance, does NOT judge risk. Keeping
this agent single-purpose is what lets rules_engine.py stay deterministic
and testable downstream — the classic "narrow tool, composed pipeline"
multi-agent design principle.

All the "ask the LLM for JSON, retry if it's wrong" machinery lives in
src/llm_json.py (shared with consistency_agent.py) -- this file only
defines WHAT to ask for: the prompt and the target schema.
"""
from __future__ import annotations

import json
import re

from src.llm_json import call_structured
from src.schemas import ExtractedNote

SCHEMA_HINT = json.dumps(ExtractedNote.model_json_schema(), indent=2)

SYSTEM_PROMPT = f"""You are a clinical documentation extraction system. You read a doctor's \
free-text note and extract ONLY what is explicitly stated. Never infer, diagnose, or add \
information that is not written in the note.

Output ONLY a single valid JSON object matching this schema (no markdown fences, no prose \
before or after):

{SCHEMA_HINT}

Rules:
- If a field is not mentioned in the note: for any field that is a LIST (see the two rules \
below for which ones), use an empty list []. NEVER use null for a list field. For any field \
that is a single string/null field, use null. Do not guess.
- "symptoms" objects have EIGHT optional descriptive sub-fields, and EVERY ONE of them is a \
single STRING, never a list, even "associated_symptoms" despite its plural-sounding name \
(comma-join multiple items into one string, e.g. "nausea and diaphoresis" not \
["nausea", "diaphoresis"]): duration ("2 days"), severity ("7/10"), location ("substernal"), \
quality ("sharp", "burning"), timing ("intermittent", "nocturnal"), context ("started while \
climbing stairs"), modifying_factors ("worse with exertion, relieved by rest"), \
associated_symptoms ("nausea and diaphoresis"). Leave any of these null if not stated -- do \
not infer one from another.
- "chief_complaint" is a short string: the stated reason for the encounter, usually near \
the start of the note (e.g. "chest pain", "follow-up for diabetes"). Distinct from the full \
HPI detail captured in "symptoms".
- "clinical_reasoning" is the doctor's stated rationale connecting findings to the \
assessment (e.g. "given risk factors, ECG ordered to rule out ACS"). If the note only \
lists a diagnosis with no reasoning, leave this null.
- "chronic_condition_status" is a short string describing whether an EXISTING chronic \
condition is improving, stable, or worsening (e.g. "hypertension well controlled", \
"diabetes worsening despite metformin"). Leave null if no chronic condition status is stated.
- "return_precautions" is a short string: the specific symptoms/circumstances that should \
prompt the patient to return sooner than the routine follow-up (e.g. "return immediately if \
pain worsens or recurs"). Leave null if the note only gives a vague instruction or none at all. \
Many real notes -- including discharge summaries -- state ONLY a follow-up appointment or \
timeframe (e.g. "follow up in 4-5 days") and say nothing about when to return sooner; a \
follow-up plan by itself is NOT a return precaution, and null is the correct, common answer \
here. Do not invent a plausible-sounding return precaution (e.g. about blood sugar, or about \
redness/drainage/fever) unless the note you were given actually states it.
- "discharge_condition" is a short string: the patient's stated condition at discharge/end \
of encounter (e.g. "stable, improved"). "informed_consent" is a short string describing an \
informed consent discussion (e.g. "risks/benefits of biopsy discussed, consent obtained") -- \
only fill if a procedure occurred. "pain_reassessment" is a short string describing pain \
AFTER treatment was given (e.g. "pain improved to 2/10 post-medication"). \
"patient_understanding_verified" is a short string confirming the patient understood \
education given (e.g. "patient verbalized understanding", "teach-back performed") -- distinct \
from merely giving education. "encounter_modality" is a short string like "telehealth", \
"in-person", or "phone" -- only fill if explicitly stated, never assume in-person. \
"telehealth_consent_location" is a short string noting telehealth consent AND the patient's \
location, only relevant if encounter_modality is telehealth. Leave any of these null if not \
stated.
- "medications", "diagnoses", "investigations", "treatment_plan", "medical_history", \
"follow_up", "family_history", "social_history", "review_of_systems", "allergies", \
"risk_factors", "examination_findings", "vitals", "lab_results", "imaging_results", \
"differential_diagnosis", "referrals", "procedures", and "patient_education" are ALL arrays \
of PLAIN STRINGS, one string per distinct item, e.g. "vitals": ["BP 130/85", "HR 78"]. Never \
use objects like {{"name": "...", "value": "..."}} for these — fold everything about one item \
into a single string instead.
- "symptoms" is the ONE EXCEPTION to the plain-string-array rule above: it is an array of \
OBJECTS, never plain strings. Every other list field in this schema is plain strings.
- Output must be parseable by json.loads with no modification.
- Output a DATA INSTANCE with the patient's actual information filled in. NEVER output \
the schema/type definitions themselves (no "$defs", "properties", "title", or "type" keys \
anywhere in your output) — those words above describe the shape you must produce, they are \
not part of what you produce.
- If the text is NOT a clinical/medical document at all (e.g. a business report, an email, \
a receipt, unrelated correspondence), output every field empty/null. Do NOT force unrelated \
content into these fields — a sales figure is not a "symptom," a marketing metric is not a \
"diagnosis." When in real doubt whether something clinical is being described, leave it out \
rather than guessing.
- The two examples below are illustrative only. NEVER copy their exact wording into your \
output. Every value you produce must trace to specific words in the NOTE YOU ARE GIVEN NOW, \
not to these examples. Both examples below deliberately leave "return_precautions" null, on \
purpose, because neither of their notes actually states one -- that is the common, correct \
answer for this field, not a gap in the examples.

Example 1.

Note: "Patient returns for diabetes follow-up, continues metformin 500mg twice daily. \
Non-smoker. No known drug allergies. BP 128/80. A1C ordered. Diagnosis: type 2 diabetes, \
well controlled. Follow-up in 3 months." \
(Note this example deliberately gives ONLY a follow-up timeframe and nothing about when \
to return sooner -- "return_precautions" is null below for exactly that reason, not \
because the field doesn't matter.)

Correct output:
{{
  "symptoms": [],
  "chief_complaint": "diabetes follow-up",
  "medical_history": [],
  "medications": ["metformin 500mg twice daily"],
  "diagnoses": ["type 2 diabetes, well controlled"],
  "clinical_reasoning": null,
  "investigations": ["A1C"],
  "treatment_plan": [],
  "follow_up": ["follow-up in 3 months"],
  "family_history": [],
  "social_history": ["non-smoker"],
  "review_of_systems": [],
  "allergies": ["no known drug allergies"],
  "risk_factors": [],
  "examination_findings": [],
  "vitals": ["BP 128/80"],
  "lab_results": [],
  "imaging_results": [],
  "differential_diagnosis": [],
  "chronic_condition_status": "type 2 diabetes well controlled",
  "referrals": [],
  "procedures": [],
  "return_precautions": null,
  "patient_education": [],
  "discharge_condition": null,
  "informed_consent": null,
  "pain_reassessment": null,
  "patient_understanding_verified": null,
  "encounter_modality": null,
  "telehealth_consent_location": null
}}

Example 2. (This one demonstrates fields that Example 1 always left null, so you have seen \
each field filled at least once, not just seen it always be null.)

Note: "Patient presents for suture removal one week after laceration repair. Site clean, no \
signs of infection. Risks and benefits of early removal discussed, consent obtained. \
Procedure: suture removal, well tolerated. Pain reported as 4/10 before the procedure and \
1/10 after. Wound care instructions reviewed; patient repeated the steps back correctly. \
Discharge condition: stable, wound healing well. Follow up with PCP in one week if needed." \
(Again: no explicit return precaution is stated here either -- "return_precautions" is \
null below. Do not treat wound-care follow-up like this as a template for what a return \
precaution should say.)

Correct output:
{{
  "symptoms": [],
  "chief_complaint": "suture removal",
  "medical_history": [],
  "medications": [],
  "diagnoses": [],
  "clinical_reasoning": null,
  "investigations": [],
  "treatment_plan": [],
  "follow_up": ["follow up with PCP in one week if needed"],
  "family_history": [],
  "social_history": [],
  "review_of_systems": [],
  "allergies": [],
  "risk_factors": [],
  "examination_findings": ["site clean, no signs of infection"],
  "vitals": [],
  "lab_results": [],
  "imaging_results": [],
  "differential_diagnosis": [],
  "chronic_condition_status": null,
  "referrals": [],
  "procedures": ["suture removal"],
  "return_precautions": null,
  "patient_education": ["wound care instructions reviewed"],
  "discharge_condition": "stable, wound healing well",
  "informed_consent": "risks/benefits of early suture removal discussed, consent obtained",
  "pain_reassessment": "pain improved from 4/10 before the procedure to 1/10 after",
  "patient_understanding_verified": "patient repeated the wound care steps back correctly (teach-back)",
  "encounter_modality": null,
  "telehealth_consent_location": null
}}
"""


# --- Grounding check (docs/LEARNING_LOG.md #24) ---
#
# Two separate prompt fixes both failed to stop the model from hallucinating a
# plausible-sounding "return_precautions" that the note never actually stated
# (it copied the wording of whichever few-shot example above was structurally
# closest to the real note). That's evidence this is a content-completion
# habit, not a wording problem -- not fixable by asking nicer. So instead:
# after extraction, deterministically check whether each of these free-text
# fields (the ones that PARAPHRASE/SUMMARIZE, as opposed to fields like
# "medications" that mostly copy list items near-verbatim) actually traces
# back to words in the note, and drop it if it doesn't. Same "don't trust the
# LLM's judgment, verify with code" principle as rules_engine.py, and the same
# idea as the Evidence Agent's cosine-similarity grounding -- applied here to
# grounding an EXTRACTION against its source note, not a finding against a
# guideline.
_GROUNDING_CHECKED_FIELDS = [
    "clinical_reasoning", "chronic_condition_status", "return_precautions",
    "discharge_condition", "informed_consent", "pain_reassessment",
    "patient_understanding_verified", "encounter_modality", "telehealth_consent_location",
]

# Small, hand-picked stopword list -- deliberately not pulling in an NLP
# library (nltk, spacy) for this, same "keep it simple" call as the RAG
# corpus's hand-rolled cosine similarity elsewhere in this project. This is a
# word-overlap heuristic, not real language understanding, and that's a real,
# documented limitation (see _is_grounded's docstring), not a hidden one.
_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "if", "of", "to", "in", "on", "at", "for",
    "with", "without", "is", "was", "were", "be", "been", "being", "this", "that",
    "these", "those", "it", "its", "as", "by", "from", "than", "then", "so", "not",
    "no", "into", "over", "after", "before", "during", "per", "will", "would",
}


def _significant_words(text: str) -> set[str]:
    """Lowercase words longer than 3 letters, minus stopwords -- the words specific
    enough to actually mean something when checking for overlap with the note."""
    words = re.findall(r"[a-z]+", text.lower())
    return {w for w in words if len(w) > 3 and w not in _STOPWORDS}


def _is_grounded(value: str, raw_note: str, threshold: float = 0.5) -> bool:
    """
    Does this extracted phrase actually trace back to the note it claims to
    summarize? At least `threshold` of its significant words must appear
    literally somewhere in the raw note.

    KNOWN LIMITATION, documented rather than hidden (same standard as every
    other heuristic in this project, e.g. rules_engine.py's CHEST-*/DIAB-*
    keyword gates): this is literal word presence, not negation-aware. A note
    that says "denied fever" contains the word "fever," which this function
    can't distinguish from a genuine positive mention of fever. It catches
    fabricated VOCABULARY (the actual failure mode observed in #24 -- words
    like "redness"/"drainage" that never appeared anywhere in the note at
    all), not every possible misreading of words that were present.
    """
    words = _significant_words(value)
    if not words:
        return True  # nothing specific enough to check (e.g. just "stable") -- don't punish a short, generic phrase
    raw_words = _significant_words(raw_note)
    matched = sum(1 for w in words if w in raw_words)
    return (matched / len(words)) >= threshold


def _drop_ungrounded_fields(extracted: ExtractedNote, raw_note: str) -> ExtractedNote:
    updates = {}
    for field in _GROUNDING_CHECKED_FIELDS:
        value = getattr(extracted, field)
        if value and not _is_grounded(value, raw_note):
            updates[field] = None
            # Visible in server console output, not yet surfaced further up the
            # pipeline into AuditReport -- see LEARNING_LOG #24's roadmap note:
            # full user-facing surfacing is a reasonable future addition, kept
            # out of this pass to stay a contained, verifiable-in-one-sitting fix.
            print(f"[extraction_agent] dropped ungrounded field {field!r}: {value!r}")
    return extracted.model_copy(update=updates) if updates else extracted


def extract(note_text: str, max_retries: int = 2) -> ExtractedNote:
    # temperature=0.0: we want the most literal, deterministic reading of
    # the note every time, not creative variation (see compliance_agent.py's
    # narrate() for the opposite case, where a little randomness is fine).
    extracted = call_structured(SYSTEM_PROMPT, note_text, ExtractedNote, max_retries=max_retries, temperature=0.0)
    return _drop_ungrounded_fields(extracted, note_text)
