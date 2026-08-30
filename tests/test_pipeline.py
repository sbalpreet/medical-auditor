"""
Deliberately no LLM calls in this file. Extraction is the only agent that
needs one, and it's an I/O boundary (a local model, later a hosted API) —
not something a fast unit test suite should depend on. Everything testable
without a model call (rules_engine math, schema validation) is tested here
directly against hand-built ExtractedNote objects.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.critic_agent import decide
from src.agents.triage import needs_review
from src.ml.dataset import RISK_LABELS, generate
from src.ml.features import FEATURE_NAMES, build_feature_vector
from src.rules_engine import compliance_score_from, evaluate, risk_level_for
from src.schemas import ComplianceFinding, ConsistencyFinding, ExtractedNote, Symptom


def test_empty_note_scores_zero():
    extracted = ExtractedNote()
    _, findings, completeness = evaluate(extracted)
    assert completeness == 0.0
    assert len(findings) > 0


def test_fully_documented_note_scores_high():
    # Phase 6 (docs/LEARNING_LOG.md #22): every field the AUTOMATED subset
    # of compliance_rules_full.csv can check must be populated for this to
    # hit 1.0 -- see rules_engine.AUTOMATION_MAP for the full list.
    extracted = ExtractedNote(
        chief_complaint="chest pain",
        symptoms=[Symptom(
            name="chest pain", duration="2 days", severity="7/10", location="substernal",
            quality="pressure-like", timing="constant", context="started at rest",
            modifying_factors="worse with exertion", associated_symptoms="diaphoresis",
        )],
        medical_history=["hypertension", "type 2 diabetes"],
        family_history=["father with MI at age 55"],
        social_history=["non-smoker, no alcohol use"],
        medications=["lisinopril 10mg daily"],
        allergies=["no known drug allergies"],
        diagnoses=["chest pain, likely angina"],
        clinical_reasoning="Given risk factors and exertional pain, ACS is high on the differential.",
        investigations=["ECG", "troponin"],
        lab_results=["troponin negative"],
        risk_factors=["hypertension", "family history of CAD"],
        differential_diagnosis=["angina", "GERD"],
        vitals=["BP 138/88"],
        chronic_condition_status="hypertension well controlled on current regimen",
        treatment_plan=["admit for serial troponins", "cardiology consult"],
        follow_up=["cardiology follow-up in 1 week post-discharge"],
        return_precautions="return immediately if pain worsens or recurs",
        patient_education=["discussed warning signs of ACS"],
        discharge_condition="stable, improved from admission",
        pain_reassessment="pain improved to 2/10 after treatment",
        patient_understanding_verified="patient verbalized understanding of warning signs",
        # procedures/encounter_modality/referrals intentionally left empty --
        # CONSENT-001/TELE-001/MEDREC-001 are gated on those fields (Phase 7,
        # docs/LEARNING_LOG.md #23) and simply don't apply to this note, same
        # as HTN-*/DIAB-*/CHEST-*'s keyword gates not applying when irrelevant.
    )
    _, findings, completeness = evaluate(extracted)
    assert completeness == 1.0
    assert findings == []


def test_partial_symptom_fields_score_between_zero_and_one():
    # Only 1 of the 8 CMS HPI elements filled (duration) -> satisfies the
    # "brief HPI" bar (HPI-001, >=1 element) but not "extended" (HPI-002,
    # >=4 elements) -- a real example of partial, not binary, documentation.
    extracted = ExtractedNote(
        symptoms=[Symptom(name="chest pain", duration="2 days")],
    )
    section_scores, findings, _ = evaluate(extracted)
    hpi_scores = {s.required_fields[0]: s.completeness for s in section_scores if s.section == "HPI"}
    assert hpi_scores["any HPI element"] == 1.0
    assert hpi_scores["4+ HPI elements"] == 0.0
    missing_sections = {f.section for f in findings}
    assert "HPI" in missing_sections


def test_risk_level_thresholds():
    assert risk_level_for(95) == "LOW"
    assert risk_level_for(80) == "LOW"
    assert risk_level_for(79.9) == "MEDIUM"
    assert risk_level_for(50) == "MEDIUM"
    assert risk_level_for(49.9) == "HIGH"


def test_weights_sum_to_one():
    # documentation_completeness is a weight-normalized average (see
    # rules_engine.evaluate) -- a note satisfying every AUTOMATED,
    # APPLICABLE rule must score exactly 1.0 regardless of how many rules
    # that turns out to be for this particular note.
    extracted = ExtractedNote(
        chief_complaint="x",
        symptoms=[Symptom(name="x", duration="x", severity="x", location="x", quality="x",
                           timing="x", context="x", modifying_factors="x", associated_symptoms="x")],
        medical_history=["x"], family_history=["x"], social_history=["x"],
        medications=["x"], allergies=["x"], diagnoses=["x"], clinical_reasoning="x",
        investigations=["x"], lab_results=["x"], risk_factors=["x"], differential_diagnosis=["x"],
        vitals=["x"], chronic_condition_status="x", treatment_plan=["x"],
        follow_up=["specific follow-up appointment in two weeks"],
        return_precautions="x", patient_education=["x"],
        discharge_condition="x", pain_reassessment="x", patient_understanding_verified="x",
    )
    _, _, completeness = evaluate(extracted)
    assert completeness == 1.0


def test_compliance_score_from_matches_formula():
    # compliance_score = 0.4*C + 0.4*G + 0.2*E, with G == C for now, so this
    # should equal 0.8*C + 0.2*E exactly (see rules_engine.compliance_score_from).
    score = compliance_score_from(documentation_completeness=0.5, evidence_quality=1.0)
    assert score == 60.0  # 0.8*0.5 + 0.2*1.0 = 0.6 -> 60.0%


def _finding(severity: str) -> ConsistencyFinding:
    return ConsistencyFinding(statement_a="a", statement_b="b", explanation="x", severity=severity)


def test_critic_does_not_escalate_without_contradictions():
    risk_level, notes = decide(compliance_score=90, consistency_findings=[])
    assert risk_level == "LOW"
    assert notes == []


def test_critic_escalates_low_risk_to_high_on_high_severity_contradiction():
    # Score alone implies LOW (90), but a high-severity contradiction must
    # force HIGH -- a note can't be "compliant" if it contradicts itself
    # about the patient's condition, no matter how complete it otherwise is.
    risk_level, notes = decide(compliance_score=90, consistency_findings=[_finding("high")])
    assert risk_level == "HIGH"
    assert len(notes) == 1


def test_critic_never_de_escalates():
    # A HIGH-implied risk score must never be pulled back down by the
    # critic, even if consistency_findings is empty -- the critic can only
    # escalate risk upward, never lower it below what the score implies.
    risk_level, notes = decide(compliance_score=10, consistency_findings=[])
    assert risk_level == "HIGH"
    assert notes == []


def test_critic_ignores_low_severity_contradictions():
    risk_level, notes = decide(compliance_score=90, consistency_findings=[_finding("low")])
    assert risk_level == "LOW"
    assert notes == []


def test_feature_vector_matches_feature_names_length():
    # If build_feature_vector() and FEATURE_NAMES ever drift apart in length,
    # zipping them (as dataset.py and ml_risk_agent.py both do) would silently
    # truncate or misalign columns instead of raising -- this test exists so
    # that drift fails loudly here instead.
    vector = build_feature_vector(
        documentation_completeness=0.5, evidence_quality=0.8,
        findings=[ComplianceFinding(section="s", missing_item="m", severity="high", guideline_reference="g")],
        consistency_findings=[_finding("medium")],
        section_scores=[],
    )
    assert len(vector) == len(FEATURE_NAMES)


def test_synthetic_dataset_shape_and_labels():
    df = generate(n_samples=50, seed=1)
    assert len(df) == 50
    assert list(df.columns) == [*FEATURE_NAMES, "risk_label"]
    assert set(df["risk_label"].unique()) <= set(RISK_LABELS)
    # documentation_completeness must be a valid 0-1 fraction for every row
    assert df["documentation_completeness"].between(0.0, 1.0).all()


def test_triage_flags_high_risk():
    flagged, reasons = needs_review(risk_level="HIGH", critic_notes=[], consistency_findings=[], ml_predicted_risk=None)
    assert flagged is True
    assert reasons


def test_triage_does_not_flag_clean_low_risk():
    flagged, reasons = needs_review(risk_level="LOW", critic_notes=[], consistency_findings=[], ml_predicted_risk="LOW")
    assert flagged is False
    assert reasons == []


def test_triage_flags_rule_ml_disagreement_even_at_low_risk():
    # LOW risk alone wouldn't trigger review, but a rule-vs-ML disagreement
    # should -- exactly the note_02 case from docs/LEARNING_LOG.md §16.
    flagged, reasons = needs_review(risk_level="LOW", critic_notes=[], consistency_findings=[], ml_predicted_risk="HIGH")
    assert flagged is True
    assert any("disagree" in r for r in reasons)


def test_triage_flags_high_severity_contradiction_even_without_escalation():
    finding = ConsistencyFinding(statement_a="a", statement_b="b", explanation="x", severity="high")
    flagged, reasons = needs_review(risk_level="LOW", critic_notes=[], consistency_findings=[finding], ml_predicted_risk=None)
    assert flagged is True


def test_synthetic_dataset_is_reproducible():
    # Same seed -> same data, every time. Reproducibility matters for a
    # research paper's experiments section: anyone re-running this should
    # get the exact numbers reported, not a different random draw.
    df1 = generate(n_samples=20, seed=7)
    df2 = generate(n_samples=20, seed=7)
    pd_testing_equal = (df1 == df2).all().all()
    assert pd_testing_equal
