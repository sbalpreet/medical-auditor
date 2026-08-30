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
- If a field is not mentioned in the note, omit it or use null/empty list. Do not guess.
- "symptoms" objects have EIGHT optional descriptive sub-fields, drawn from explicit text \
only: duration ("2 days"), severity ("7/10"), location ("substernal"), quality ("sharp", \
"burning"), timing ("intermittent", "nocturnal"), context ("started while climbing stairs"), \
modifying_factors ("worse with exertion, relieved by rest"), associated_symptoms \
("nausea and diaphoresis"). Leave any of these null if not stated -- do not infer one from \
another.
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
pain worsens or recurs"). Leave null if the note only gives a vague instruction or none at all.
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

Example.

Note: "Patient returns for diabetes follow-up, continues metformin 500mg twice daily. \
Non-smoker. No known drug allergies. BP 128/80. A1C ordered. Diagnosis: type 2 diabetes, \
well controlled. Follow-up in 3 months, return sooner if experiencing frequent low blood sugars."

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
  "return_precautions": "return sooner if experiencing frequent low blood sugars",
  "patient_education": [],
  "discharge_condition": null,
  "informed_consent": null,
  "pain_reassessment": null,
  "patient_understanding_verified": null,
  "encounter_modality": null,
  "telehealth_consent_location": null
}}
"""


def extract(note_text: str, max_retries: int = 2) -> ExtractedNote:
    # temperature=0.0: we want the most literal, deterministic reading of
    # the note every time, not creative variation (see compliance_agent.py's
    # narrate() for the opposite case, where a little randomness is fine).
    return call_structured(SYSTEM_PROMPT, note_text, ExtractedNote, max_retries=max_retries, temperature=0.0)
