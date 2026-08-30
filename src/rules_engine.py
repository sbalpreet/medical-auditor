"""
Deterministic rule evaluation — the "Documentation Compliance Agent" logic.

Deliberately NOT an LLM call, same reasoning as always in this project: the
LLM's only job (in extraction_agent.py) is turning free text into
structured fields; whether those fields satisfy a rule is a plain boolean/
arithmetic check anyone can audit and unit-test.

Phase 6 rewrite (docs/LEARNING_LOG.md #22): the rule *source* changed from
an 8-rule hand-authored JSON to a 187-row CSV (`compliance_rules_full.csv`)
covering CMS E/M, ICD-10-CM, and condition-specific documentation
requirements. Not every row in that CSV can be checked from note text
alone -- see AUTOMATION_MAP and NOT_AUTOMATABLE_REASONS below for exactly
which ~40 rules this module actually evaluates, and why the other ~147
don't have a handler yet. That honesty is deliberate: claiming to check
187 rules while only 40 are real would be a worse failure than the
schema-echo bug this project already found and fixed once.

This module computes "C" (documentation_completeness) in the scoring
formula (see src/agents/report_agent.py for the full formula and how C/G/E
get combined into the final score). "G" (guideline_compliance) is still
derived from this same rule set -- see PHASE_2_SCORING_NOTE.
"""
from __future__ import annotations

import csv
import re
from pathlib import Path
from typing import Callable

from src.schemas import ExtractedNote, SectionScore, ComplianceFinding

# Phase 7 (docs/LEARNING_LOG.md #23): the ACTIVE rule set is now
# compliance_rules_active.csv -- a curated 46-rule file where every row
# is automated, built by scripts/build_active_rules.py from the 39
# already-working Phase 6 rules plus 7 newly researched ones (Joint
# Commission / AMA / CMS standards this project hadn't drawn on before).
# The original 258-rule compliance_rules_full.csv still exists as a
# broader reference/citation library (only ~20% of it was ever checkable
# from note text alone -- see its own AUTOMATION_MAP-era history in
# LEARNING_LOG #22) but is no longer what the running system scores against.
RULES_CSV_PATH = Path(__file__).resolve().parent.parent / "data" / "guidelines" / "compliance_rules_active.csv"


def load_rules() -> list[dict]:
    """Read every row of the compliance rules CSV as a plain dict (rule_id,
    section, requirement, severity, weight, condition, guideline_source,
    description, validation_logic, recommendation)."""
    with RULES_CSV_PATH.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


# ---------------------------------------------------------------------------
# Applicability gating (the CSV's "condition" column).
#
# Most rules apply to every note ("All patient encounters", etc.) -- those
# need no gate. A handful only make sense for a specific presenting
# condition (chest pain, diabetes, hypertension, ...). Gating on whether a
# keyword for that condition appears in the ALREADY-EXTRACTED chief
# complaint/diagnoses/symptom names is a deterministic substring check, not
# a new LLM judgment call -- but it IS a heuristic, and an imperfect one:
# a note that discusses diabetes only as a risk factor for something else
# would still trigger the DIAB-* bundle. Flagged here rather than presented
# as infallible, same honesty standard as everywhere else in this project.
# ---------------------------------------------------------------------------
_CONDITION_KEYWORDS: dict[str, list[str]] = {
    "CHEST": ["chest pain", "angina", "acs", "chest discomfort", "chest tightness"],
    "DIAB": ["diabet"],
    "HTN": ["hypertension", "htn", "high blood pressure"],
    "DDX": ["chest pain", "abdominal pain", "headache", "dyspnea", "shortness of breath"],
}


def _note_keyword_text(extracted: ExtractedNote) -> str:
    parts = [extracted.chief_complaint or ""]
    parts += extracted.diagnoses
    parts += [s.name for s in extracted.symptoms]
    return " ".join(parts).lower()


def _has_documented_severity(extracted: ExtractedNote) -> bool:
    return any(s.severity for s in extracted.symptoms)


def _looks_like_telehealth(extracted: ExtractedNote) -> bool:
    modality = (extracted.encounter_modality or "").lower()
    return any(kw in modality for kw in ["telehealth", "video", "virtual", "telemedicine"])


# Structural gates (Phase 7, docs/LEARNING_LOG.md #23): unlike
# _CONDITION_KEYWORDS above (which gates on a chief-complaint/diagnosis
# keyword), these gate on whether a DIFFERENT field the note already
# captured is non-empty -- e.g. CONSENT-001 only applies if `procedures`
# is non-empty. This is the same "trigger must be independently
# observable, not assumed" principle applied throughout this module, just
# checking a structured field instead of a keyword.
_STRUCTURAL_GATES: dict[str, Callable[[ExtractedNote], bool]] = {
    "CONSENT-001": lambda e: bool(e.procedures),
    "PAIN-REASSESS-001": lambda e: _has_documented_severity(e) and bool(e.treatment_plan),
    "EDU-002": lambda e: bool(e.patient_education),
    "TELE-001": lambda e: _looks_like_telehealth(e),
    "MEDREC-001": lambda e: bool(e.referrals),
}


def _condition_applies(rule_id: str, extracted: ExtractedNote) -> bool:
    gate = _STRUCTURAL_GATES.get(rule_id)
    if gate is not None:
        return gate(extracted)
    prefix = rule_id.split("-")[0]
    keywords = _CONDITION_KEYWORDS.get(prefix)
    if keywords is None:
        return True
    return any(kw in _note_keyword_text(extracted) for kw in keywords)


# ---------------------------------------------------------------------------
# Generic field-level scorers, same (completeness, required_fields,
# present_fields) contract as Phase 1-5. Each takes the target field name(s)
# already resolved by AUTOMATION_MAP below.
# ---------------------------------------------------------------------------

def _list_nonempty(extracted: ExtractedNote, target: str) -> tuple[float, list[str], list[str]]:
    value: list = getattr(extracted, target)
    return (1.0 if value else 0.0), [target], ([target] if value else [])


def _text_present(extracted: ExtractedNote, target: str) -> tuple[float, list[str], list[str]]:
    value = getattr(extracted, target)
    present = bool(value and value.strip())
    return (1.0 if present else 0.0), [target], ([target] if present else [])


def _any_of(extracted: ExtractedNote, targets: list[str]) -> tuple[float, list[str], list[str]]:
    """At least one of several fields must be non-empty (e.g. lab OR imaging results)."""
    present = [t for t in targets if getattr(extracted, t)]
    return (1.0 if present else 0.0), targets, present


_VAGUE_FOLLOWUP_PHRASES = ["as needed", "prn", "if worse", "if symptoms persist", "call if needed"]


def _followup_specific(extracted: ExtractedNote) -> tuple[float, list[str], list[str]]:
    """FU-001: a follow-up plan must exist AND not be ONLY vague phrasing."""
    items = extracted.follow_up
    if not items:
        return 0.0, ["follow_up"], []
    specific = [item for item in items if not any(p in item.lower() for p in _VAGUE_FOLLOWUP_PHRASES) or len(item.split()) > 4]
    return (1.0 if specific else 0.0), ["follow_up"], (["follow_up"] if specific else [])


def _pfsh_any_area(extracted: ExtractedNote) -> tuple[float, list[str], list[str]]:
    """PFSH-001: at least one of the three PFSH areas has >=1 item."""
    areas = {"medical_history": extracted.medical_history, "family_history": extracted.family_history, "social_history": extracted.social_history}
    present = [name for name, value in areas.items() if value]
    return (1.0 if present else 0.0), list(areas), present


# HPI's eight CMS elements live on each Symptom, not as top-level fields --
# handled separately (see _evaluate_hpi_rules) rather than through
# AUTOMATION_MAP, since one rule (HPI-001/002) aggregates across all eight
# elements and the rest (HPI-003..010) each check one specific element.
_HPI_ELEMENTS = ["location", "severity", "duration", "quality", "timing", "context", "modifying_factors", "associated_symptoms"]
_HPI_ELEMENT_RULE_IDS = {"location": "HPI-003", "severity": "HPI-004", "duration": "HPI-005", "quality": "HPI-006",
                          "timing": "HPI-007", "context": "HPI-008", "modifying_factors": "HPI-009", "associated_symptoms": "HPI-010"}


def _evaluate_hpi_rules(extracted: ExtractedNote, rules_by_id: dict[str, dict]) -> list[tuple[dict, float, list[str], list[str]]]:
    results = []
    n = len(extracted.symptoms)

    for element, rule_id in _HPI_ELEMENT_RULE_IDS.items():
        rule = rules_by_id.get(rule_id)
        if rule is None:
            continue
        if n == 0:
            results.append((rule, 0.0, [element], []))
            continue
        filled = sum(1 for s in extracted.symptoms if getattr(s, element))
        completeness = filled / n
        results.append((rule, completeness, [element], [element] if filled == n else ([f"{element} (partial)"] if filled else [])))

    max_elements_documented = max((sum(1 for e in _HPI_ELEMENTS if getattr(s, e)) for s in extracted.symptoms), default=0)
    if "HPI-001" in rules_by_id:  # brief HPI: at least 1 of 8 elements on some symptom
        met = max_elements_documented >= 1
        results.append((rules_by_id["HPI-001"], 1.0 if met else 0.0, ["any HPI element"], ["any HPI element"] if met else []))
    if "HPI-002" in rules_by_id:  # extended HPI: at least 4 of 8 elements on some symptom
        met = max_elements_documented >= 4
        results.append((rules_by_id["HPI-002"], 1.0 if met else 0.0, ["4+ HPI elements"], ["4+ HPI elements"] if met else []))

    return results


# ---------------------------------------------------------------------------
# AUTOMATION_MAP: how each rule in compliance_rules_active.csv is actually
# checked. rule_id -> a zero-argument-except-extracted callable returning
# the (completeness, required_fields, present_fields) contract above.
# Phase 7 (docs/LEARNING_LOG.md #23): unlike Phase 6's compliance_rules_full.csv
# (258 rules, only 52 automated), the active CSV is curated so EVERY row
# has an entry here (or is one of the 10 HPI rules / the 1 raw-text
# abbreviation rule handled separately below) -- NOT_AUTOMATABLE_REASONS
# still exists for robustness (any rule added later without a handler yet
# falls through to it, reported honestly rather than silently skipped),
# but is not expected to have real entries against the current active CSV.
# ---------------------------------------------------------------------------
AUTOMATION_MAP: dict[str, Callable[[ExtractedNote], tuple[float, list[str], list[str]]]] = {
    "CC-001": lambda e: _text_present(e, "chief_complaint"),
    "PFSH-001": _pfsh_any_area,
    "PFSH-005": lambda e: _list_nonempty(e, "medical_history"),
    "PFSH-006": lambda e: _list_nonempty(e, "family_history"),
    "PFSH-007": lambda e: _list_nonempty(e, "social_history"),
    "MDM-001": lambda e: _list_nonempty(e, "diagnoses"),
    "MDM-004": lambda e: _list_nonempty(e, "treatment_plan"),
    "MDM-006": lambda e: _list_nonempty(e, "investigations"),
    "MDM-007": lambda e: _any_of(e, ["lab_results", "imaging_results"]),
    "MDM-008": lambda e: _list_nonempty(e, "risk_factors"),
    "GEN-007": lambda e: _list_nonempty(e, "risk_factors"),
    "PLAN-001": lambda e: _list_nonempty(e, "treatment_plan"),
    "PLAN-002": lambda e: _list_nonempty(e, "medications"),
    "PLAN-003": lambda e: _list_nonempty(e, "follow_up"),
    "PLAN-004": lambda e: _list_nonempty(e, "patient_education"),
    "MED-001": lambda e: _list_nonempty(e, "medications"),
    "MED-003": lambda e: _list_nonempty(e, "allergies"),
    "DX-004": lambda e: _text_present(e, "chronic_condition_status"),
    "FU-001": _followup_specific,
    "FU-002": lambda e: _text_present(e, "return_precautions"),
    "CHEST-002": lambda e: _list_nonempty(e, "risk_factors"),
    "CHEST-003": lambda e: _list_nonempty(e, "lab_results"),
    "CHEST-005": lambda e: _list_nonempty(e, "differential_diagnosis"),
    "DIAB-004": lambda e: _list_nonempty(e, "lab_results"),
    "DIAB-008": lambda e: _list_nonempty(e, "medications"),
    "HTN-003": lambda e: _list_nonempty(e, "vitals"),
    "HTN-004": lambda e: _text_present(e, "chronic_condition_status"),
    "HTN-006": lambda e: _list_nonempty(e, "medications"),
    "DDX-001": lambda e: _list_nonempty(e, "differential_diagnosis"),
    # Phase 7 (docs/LEARNING_LOG.md #23) -- 6 of the 7 newly researched
    # rules; DQ-DONOTUSE-001 is handled separately below since it checks
    # raw note TEXT, not a structured field (see _check_do_not_use()).
    "DISCHARGE-001": lambda e: _text_present(e, "discharge_condition"),
    "CONSENT-001": lambda e: _text_present(e, "informed_consent"),
    "PAIN-REASSESS-001": lambda e: _text_present(e, "pain_reassessment"),
    "EDU-002": lambda e: _text_present(e, "patient_understanding_verified"),
    "TELE-001": lambda e: _text_present(e, "telehealth_consent_location"),
    "MEDREC-001": lambda e: _list_nonempty(e, "medications"),
}

# The Joint Commission's official "Do Not Use" abbreviation list (DQ-DONOTUSE-001).
# Patterns, not plain substrings, for two reasons: (1) trailing/missing
# zeroes are numeric patterns, not words; (2) word-boundary matching avoids
# flagging "U" or "MS" inside unrelated words. Known, flagged limitation:
# "MS" is also the standard abbreviation for multiple sclerosis, a real
# diagnosis -- this check can genuinely misfire on an MS diagnosis note,
# same category of false-positive risk as this module's other keyword-based
# heuristics (_CONDITION_KEYWORDS above). Not silently assumed reliable.
_DO_NOT_USE_PATTERNS: list[tuple[re.Pattern, str]] = [
    (re.compile(r"\b\d+\s*U\b(?!nit)", re.IGNORECASE), "U (write 'units')"),
    (re.compile(r"\bIU\b", re.IGNORECASE), "IU (write 'International Units')"),
    (re.compile(r"\bQ\.?\s?D\.?\b", re.IGNORECASE), "QD/Q.D. (write 'daily')"),
    (re.compile(r"\bQ\.?\s?O\.?\s?D\.?\b", re.IGNORECASE), "QOD/Q.O.D. (write 'every other day')"),
    (re.compile(r"\bMSO4\b", re.IGNORECASE), "MSO4 (write 'morphine sulfate')"),
    (re.compile(r"\bMgSO4\b", re.IGNORECASE), "MgSO4 (write 'magnesium sulfate')"),
    (re.compile(r"\bMS\b"), "MS (ambiguous -- write 'morphine sulfate' or 'magnesium sulfate'; if this is Multiple Sclerosis, this is a known false positive, see docs/LEARNING_LOG.md #23)"),
    (re.compile(r"\b\d+\.0\s*(mg|mcg|ml|g|units?)\b", re.IGNORECASE), "trailing zero (write '5 mg' not '5.0 mg')"),
    (re.compile(r"(?<!\d)\.\d+\s*(mg|mcg|ml|g|units?)\b", re.IGNORECASE), "missing leading zero (write '0.5 mg' not '.5 mg')"),
]


def _check_do_not_use(raw_note: str) -> tuple[float, list[str], list[str]]:
    violations = sorted({label for pattern, label in _DO_NOT_USE_PATTERNS if pattern.search(raw_note)})
    return (0.0 if violations else 1.0), ["no banned abbreviations"], (violations if violations else ["no banned abbreviations"])

# Rule_ids automated OUTSIDE AUTOMATION_MAP (handled specially, listed here
# so coverage counting/reporting knows they're covered too).
_HPI_AUTOMATED_IDS = {"HPI-001", "HPI-002", "HPI-003", "HPI-004", "HPI-005", "HPI-006", "HPI-007", "HPI-008", "HPI-009", "HPI-010"}

# Why the rest aren't automated, grouped by the underlying reason rather
# than repeated 147 times. Matched against a rule's ID prefix or section;
# falls through to a generic reason if nothing matches.
NOT_AUTOMATABLE_REASONS: list[tuple[Callable[[dict], bool], str]] = [
    (lambda r: r["rule_id"].startswith("AUDIT-") or r["rule_id"].startswith("EXTRACT-") or r["rule_id"] == "DQ-006",
     "This is a target/spec for the auditor system itself, not a per-note documentation check -- see scripts/slo_scorecard.py, which tracks these against actual system behavior instead."),
    (lambda r: r["rule_id"].startswith("ICD-") or r["rule_id"].startswith("PRINC-") or r["rule_id"].startswith("OUTPT-")
     or r["rule_id"].startswith("ADDL-") or r["rule_id"].startswith("FRAC-") or r["rule_id"].startswith("SEPSIS-")
     or r["rule_id"].startswith("NEOPL-") or r["rule_id"].startswith("PREG-") or r["rule_id"].startswith("WOUND-"),
     "Requires an actual assigned ICD-10-CM code to cross-reference against -- this project extracts diagnosis TEXT, not billing codes, so there is nothing to check this rule against yet."),
    (lambda r: r["rule_id"].startswith("EM-") or r["rule_id"].startswith("HIST-") or r["rule_id"].endswith("-EXAM-002")
     or r["rule_id"].endswith("-EXAM-003") or r["rule_id"] in ("EXAM-001", "EXAM-002", "EXAM-003", "EXAM-004", "EXAM-005", "MDM-009"),
     "Requires knowing which E/M history/exam LEVEL is being billed/claimed for this encounter -- that's a separate billing-complexity determination this project doesn't make, not something inferable from note text alone."),
    (lambda r: r["rule_id"].endswith("-EXAM-001") and r["rule_id"] not in ("EXAM-001",),
     "Requires a structured single-organ physical exam finding library (this project only extracts free-form examination_findings text, not per-organ-system bullet elements) -- candidate for a future schema expansion, not built yet."),
    (lambda r: r["section"] == "Documentation Quality" or r["rule_id"] in ("GEN-001", "GEN-002", "GEN-003", "GEN-005", "GEN-006", "GEN-008", "GEN-009", "GEN-010"),
     "Requires EHR audit-trail metadata this project never receives (signature timestamps, encounter dates, prior-encounter comparison, claim data) -- input here is note TEXT only, not the surrounding EHR record."),
    (lambda r: True,  # fallback for everything else not yet mapped
     "Not yet automated -- either needs a structured field this project's ExtractedNote schema doesn't capture yet, or a condition/trigger that isn't independently observable from already-extracted fields without assuming the answer. A real gap, not a hidden one; see docs/LEARNING_LOG.md #22 for the full reasoning on scope."),
]


def _not_automatable_reason(rule: dict) -> str:
    for predicate, reason in NOT_AUTOMATABLE_REASONS:
        if predicate(rule):
            return reason
    return "Not yet automated."


def automation_coverage() -> dict:
    """Static (note-independent) summary of how much of the active rule
    CSV this module actually evaluates -- used by scripts/slo_scorecard.py
    and worth showing in the paper's methodology section directly. Against
    compliance_rules_active.csv (Phase 7) this should read at or near
    100% by construction; compliance_rules_full.csv's much lower coverage
    (52/258) is the historical reason that file is no longer the active
    source -- see docs/LEARNING_LOG.md #22 and #23."""
    rules = load_rules()
    automated_ids = set(AUTOMATION_MAP) | _HPI_AUTOMATED_IDS | {"DQ-DONOTUSE-001"}
    automated = [r for r in rules if r["rule_id"] in automated_ids]
    not_automated = [r for r in rules if r["rule_id"] not in automated_ids]
    return {
        "total_rules": len(rules),
        "automated_count": len(automated),
        "not_automated_count": len(not_automated),
        "automated_rule_ids": sorted(automated_ids),
        "not_automated": [{"rule_id": r["rule_id"], "section": r["section"], "reason": _not_automatable_reason(r)} for r in not_automated],
    }


def evaluate(extracted: ExtractedNote, raw_note: str | None = None) -> tuple[list[SectionScore], list[ComplianceFinding], float]:
    """
    Runs every AUTOMATED, APPLICABLE rule in compliance_rules_active.csv
    against one ExtractedNote. `raw_note` is optional and only used by
    DQ-DONOTUSE-001 (the one rule that scans the note's literal TEXT for
    banned abbreviations, not a structured field) -- if omitted, that one
    rule is simply skipped for this call rather than raising, since some
    callers (tests, the synthetic ML dataset generator) don't have a raw
    note to pass. Same return contract as Phase 1-6:

      section_scores -- one SectionScore per evaluated rule
      findings       -- one ComplianceFinding per rule that scored < 1.0
      documentation_completeness -- "C", a weight-normalized average across
                                     only the rules that actually applied
                                     and were actually evaluated for this
                                     note (a condition-gated rule that
                                     didn't apply here is excluded from
                                     both the numerator and denominator,
                                     not counted as a failure)
    """
    rules = load_rules()
    rules_by_id = {r["rule_id"]: r for r in rules}

    section_scores: list[SectionScore] = []
    findings: list[ComplianceFinding] = []
    weighted_sum = 0.0
    weight_total = 0.0

    def _record(rule: dict, completeness: float, required_fields: list[str], present_fields: list[str]) -> None:
        nonlocal weighted_sum, weight_total
        completeness = max(0.0, min(1.0, completeness))
        weight = float(rule["weight"])
        section_scores.append(SectionScore(
            section=rule["section"], required_fields=required_fields, present_fields=present_fields,
            completeness=round(completeness, 3), weight=weight,
        ))
        weighted_sum += completeness * weight
        weight_total += weight
        if completeness < 1.0:
            findings.append(ComplianceFinding(
                section=rule["section"], missing_item=rule["recommendation"],
                severity=rule["severity"].lower(), guideline_reference=f'{rule["guideline_source"]} ({rule["rule_id"]})',
            ))

    for rule in rules:
        rule_id = rule["rule_id"]
        if rule_id in _HPI_AUTOMATED_IDS:
            continue  # handled in the batch call below
        if rule_id == "DQ-DONOTUSE-001":
            if raw_note:
                _record(rule, *_check_do_not_use(raw_note))
            continue
        handler = AUTOMATION_MAP.get(rule_id)
        if handler is None or not _condition_applies(rule_id, extracted):
            continue
        _record(rule, *handler(extracted))

    for rule, completeness, required_fields, present_fields in _evaluate_hpi_rules(extracted, rules_by_id):
        _record(rule, completeness, required_fields, present_fields)

    documentation_completeness = round(weighted_sum / weight_total, 4) if weight_total > 0 else 0.0
    return section_scores, findings, documentation_completeness


def compliance_score_from(documentation_completeness: float, evidence_quality: float) -> float:
    """
    compliance_score = 0.4*C + 0.4*G + 0.2*E, expressed as a 0-100 number.
    G currently equals C (see PHASE_2_SCORING_NOTE in report_agent.py for
    why G isn't independent yet -- unchanged by the Phase 6 rule expansion,
    since both C and G are still computed from the same evaluate() call).

    This is the ONLY place this formula is computed. Both graph.py's
    critic_node (which needs the score to decide risk_level) and
    report_agent.build_report (which needs it for the final report) call
    this function rather than each computing it themselves.
    """
    C = documentation_completeness
    G = documentation_completeness
    E = evidence_quality
    return round((0.4 * C + 0.4 * G + 0.2 * E) * 100, 1)


def risk_level_for(compliance_score_pct: float) -> str:
    """Provisional, hand-picked thresholds -- not clinically validated. A
    real validation would compare these cutoffs against expert-reviewer
    labels and adjust; see docs/LEARNING_LOG.md's roadmap."""
    if compliance_score_pct >= 80:
        return "LOW"
    if compliance_score_pct >= 50:
        return "MEDIUM"
    return "HIGH"


def is_extraction_empty(extracted: ExtractedNote) -> bool:
    """
    Deterministic check: did the Extraction Agent find literally nothing
    clinical in this document? See docs/LEARNING_LOG.md #21 for why this
    exists (distinguishing "not a clinical document" from "badly
    documented clinical document") -- updated for Phase 6's expanded
    schema so a note with ONLY the new fields populated (e.g. only
    review_of_systems) isn't wrongly flagged as empty.
    """
    list_fields = [
        extracted.symptoms, extracted.medical_history, extracted.medications, extracted.diagnoses,
        extracted.investigations, extracted.treatment_plan, extracted.follow_up, extracted.family_history,
        extracted.social_history, extracted.review_of_systems, extracted.allergies, extracted.risk_factors,
        extracted.examination_findings, extracted.vitals, extracted.lab_results, extracted.imaging_results,
        extracted.differential_diagnosis, extracted.referrals, extracted.procedures, extracted.patient_education,
    ]
    text_fields = [extracted.chief_complaint, extracted.clinical_reasoning, extracted.chronic_condition_status, extracted.return_precautions]
    return not (any(list_fields) or any(f and f.strip() for f in text_fields))


def recommendations_for(findings: list[ComplianceFinding]) -> list[str]:
    """Turns the findings list into a de-duplicated, capitalized list of
    plain-English recommendations for the report (e.g. for display in the
    dashboard's 'Recommendations' section)."""
    seen: set[str] = set()
    recs: list[str] = []
    for f in findings:
        if f.missing_item not in seen:
            seen.add(f.missing_item)
            recs.append(f.missing_item[0].upper() + f.missing_item[1:] if not f.missing_item[0].isupper() else f.missing_item)
    return recs
