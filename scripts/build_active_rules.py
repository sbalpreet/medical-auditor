"""
Builds data/guidelines/compliance_rules_active.csv -- Phase 7 (docs/LEARNING_LOG.md
#23): a curated rule set where EVERY row is actually automated, replacing
compliance_rules_full.csv's 258 rows (only 52 automated) as the rule
engine's active data source.

Two sources feed this file:
1. The 39 rules from compliance_rules_full.csv that were already
   automated in Phase 6 (via rules_engine.AUTOMATION_MAP), MINUS 3 exact
   duplicates (CC-002/GEN-004 duplicated CC-001's chief_complaint check;
   DX-001 duplicated MDM-001's diagnoses check) -- keeping them added no
   real signal, just three near-identical findings on the same missing
   field.
2. 6 NEW rules, researched from real documentation-quality sources this
   project hadn't cited yet (Joint Commission, AMA, CMS) -- see each
   row's guideline_source below for the actual standard, and
   docs/LEARNING_LOG.md #23 for why each was chosen and how it's checked.

Run once: `python -m scripts.build_active_rules`. Deterministic --
re-running regenerates the identical file from compliance_rules_full.csv
plus the NEW_RULES list below.
"""
from __future__ import annotations

import csv
from pathlib import Path

FULL_CSV = Path(__file__).resolve().parent.parent / "data" / "guidelines" / "compliance_rules_full.csv"
ACTIVE_CSV = Path(__file__).resolve().parent.parent / "data" / "guidelines" / "compliance_rules_active.csv"

# Exact duplicates dropped -- see module docstring.
DROP_DUPLICATES = {"CC-002", "GEN-004", "DX-001"}

# The 39 rules that were already automated in Phase 6 stay verbatim
# (same rule_id, text, and citation) -- only the FILE they live in changes.
KEEP_FROM_PHASE_6 = {
    "CC-001", "HPI-001", "HPI-002", "HPI-003", "HPI-004", "HPI-005", "HPI-006", "HPI-007",
    "HPI-008", "HPI-009", "HPI-010", "PFSH-001", "PFSH-005", "PFSH-006", "PFSH-007",
    "MDM-001", "MDM-004", "MDM-006", "MDM-007", "MDM-008", "GEN-007", "PLAN-001", "PLAN-002",
    "PLAN-003", "PLAN-004", "MED-001", "MED-003", "DX-004", "FU-001", "FU-002",
    "CHEST-002", "CHEST-003", "CHEST-005", "DIAB-004", "DIAB-008", "HTN-003", "HTN-004",
    "HTN-006", "DDX-001",
}
assert not (KEEP_FROM_PHASE_6 & DROP_DUPLICATES)

FIELDNAMES = ["rule_id", "section", "requirement", "severity", "weight", "condition",
              "guideline_source", "description", "validation_logic", "recommendation"]

# New rules, researched from real documentation-quality standards this
# project hadn't drawn on before (all August 2026 web research -- see
# docs/LEARNING_LOG.md #23 for the search queries and what each source
# actually said, not just the citation).
NEW_RULES = [
    {
        "rule_id": "DISCHARGE-001", "section": "Discharge",
        "requirement": "Patient's condition at discharge or end of encounter must be documented",
        "severity": "High", "weight": "10", "condition": "All patient encounters",
        "guideline_source": "Joint Commission Record of Care standard RC.02.04.01 (discharge summary required elements)",
        "description": "The Joint Commission requires six elements in every discharge summary, including the patient's discharge condition -- one of the most frequently cited deficiencies in survey reports.",
        "validation_logic": "Search for explicit documentation of the patient's condition at discharge/end of encounter. Flag as MISSING if not found.",
        "recommendation": "Add a clear statement of the patient's condition at discharge (e.g. improved, stable, unchanged).",
    },
    {
        "rule_id": "CONSENT-001", "section": "Informed Consent",
        "requirement": "Informed consent discussion must be documented before a procedure",
        "severity": "High", "weight": "10", "condition": "Encounters where a procedure was performed or ordered",
        "guideline_source": "AMA Code of Medical Ethics, Opinion 2.1.1 (Informed Consent)",
        "description": "Physicians must document the informed consent conversation and the patient's decision in the medical record -- covering diagnosis, the nature/purpose of the intervention, and the risks/benefits/alternatives discussed.",
        "validation_logic": "If any procedure was performed or ordered, search for explicit documentation of an informed consent discussion. Flag as MISSING if not found.",
        "recommendation": "Document the informed consent discussion: diagnosis, nature and purpose of the procedure, and risks/benefits/alternatives discussed with the patient.",
    },
    {
        "rule_id": "PAIN-REASSESS-001", "section": "Pain Management",
        "requirement": "Pain must be reassessed after an intervention is provided",
        "severity": "Medium", "weight": "5", "condition": "Encounters where pain severity was documented and treatment was given",
        "guideline_source": "The Joint Commission, Pain Assessment and Management standards",
        "description": "Reassessment of pain after treatment is a core Joint Commission pain management requirement, not just the initial severity rating.",
        "validation_logic": "If a symptom's severity was documented AND a treatment plan exists, search for documentation of a pain reassessment after the intervention. Flag as MISSING if not found.",
        "recommendation": "Document a pain reassessment after treatment was given (e.g. 'pain improved to 3/10 after medication').",
    },
    {
        "rule_id": "EDU-002", "section": "Patient Education",
        "requirement": "Patient's understanding of education or instructions provided must be verified",
        "severity": "Medium", "weight": "5", "condition": "Encounters where patient education was provided",
        "guideline_source": "The Joint Commission, standard PC.02.03.01 (patient education)",
        "description": "Giving education is not the same as confirming it was understood -- Joint Commission PC.02.03.01 expects verification of comprehension (e.g. the teach-back method), not just a record that materials were handed over.",
        "validation_logic": "If patient education was documented, search for explicit verification the patient understood it (e.g. 'patient verbalized understanding', teach-back performed). Flag as MISSING if education was given but understanding wasn't verified.",
        "recommendation": "Document verification of the patient's understanding (e.g. teach-back), not just that education was provided.",
    },
    {
        "rule_id": "TELE-001", "section": "Telehealth",
        "requirement": "For telehealth encounters, patient consent and patient location must be documented",
        "severity": "Medium", "weight": "5", "condition": "Encounters conducted via telehealth",
        "guideline_source": "CMS telehealth documentation requirements; HHS Telehealth.HHS.gov informed consent guidance",
        "description": "Medicare requires documented (verbal or written) patient consent for telehealth, and the patient's location must be documented in enough detail to meet audit requirements.",
        "validation_logic": "If the encounter modality indicates telehealth, search for documentation of both telehealth consent and the patient's location. Flag as MISSING if either is absent.",
        "recommendation": "Document that telehealth consent was obtained and the patient's location during the visit.",
    },
    {
        "rule_id": "MEDREC-001", "section": "Medication Reconciliation",
        "requirement": "When a referral or transfer of care occurs, the current medication list must be reconciled and documented",
        "severity": "High", "weight": "10", "condition": "Encounters where a referral or transfer of care occurred",
        "guideline_source": "The Joint Commission, National Patient Safety Goal (medication reconciliation across transitions of care)",
        "description": "A complete, reconciled medication list must be communicated at every transition of care -- one of the Joint Commission's National Patient Safety Goals, specifically because medication errors cluster at transition points.",
        "validation_logic": "If a referral or transfer of care was documented, verify the current medication list was also documented for that encounter. Flag as MISSING if a referral exists with no medication list.",
        "recommendation": "Document the current, reconciled medication list before referring or transferring the patient's care.",
    },
    {
        "rule_id": "DQ-DONOTUSE-001", "section": "Documentation Quality",
        "requirement": "Dangerous or ambiguous abbreviations from the Joint Commission 'Do Not Use' list must be avoided",
        "severity": "Medium", "weight": "5", "condition": "All clinical documentation",
        "guideline_source": "The Joint Commission, Official \"Do Not Use\" List",
        "description": "Abbreviations like 'U' for units, 'QD'/'QOD', trailing zeroes, and 'MS'/'MSO4'/'MgSO4' are officially banned because they've caused real medication errors -- this is the one rule in this set checked against the raw note text directly, not the structured extraction, since it's about exact wording, not content.",
        "validation_logic": "Scan the raw note text for any of the officially banned abbreviations/notations. Flag as a violation if any are found, listing which ones.",
        "recommendation": "Replace ambiguous/dangerous abbreviations with their full, unambiguous terms (e.g. 'units' not 'U', 'daily' not 'QD').",
    },
]


def main() -> None:
    with FULL_CSV.open(encoding="utf-8-sig", newline="") as f:
        all_rows = list(csv.DictReader(f))

    kept = [r for r in all_rows if r["rule_id"] in KEEP_FROM_PHASE_6]
    missing = KEEP_FROM_PHASE_6 - {r["rule_id"] for r in kept}
    if missing:
        raise SystemExit(f"Expected rule_ids not found in {FULL_CSV.name}: {missing}")

    final_rows = kept + NEW_RULES

    with ACTIVE_CSV.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDNAMES)
        writer.writeheader()
        writer.writerows(final_rows)

    print(f"Wrote {len(final_rows)} rules ({len(kept)} carried over + {len(NEW_RULES)} new) to {ACTIVE_CSV}")


if __name__ == "__main__":
    main()
