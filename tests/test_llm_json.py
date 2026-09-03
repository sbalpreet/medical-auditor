"""
Regression tests for llm_json._coerce_to_schema_shape(), using the exact
malformed shapes actually observed from a real Ollama call (docs/LEARNING_LOG.md
#22/#23/#24/#26) -- not made-up edge cases. No LLM call needed: this function is
pure data transformation, so it's tested the same fast, no-network way as
rules_engine.py (see test_pipeline.py's module docstring).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.llm_json import _coerce_to_schema_shape
from src.schemas import ConsistencyFinding, ExtractedNote, Symptom


def test_dict_wrapped_strings_in_plain_string_list_are_flattened():
    # observed verbatim from a real COPD discharge summary: the model wrapped
    # each medical_history/diagnoses/follow_up item in {"name": ...} instead
    # of a bare string.
    data = {
        "medical_history": [{"name": "COPD"}, {"name": "bronchospasm"}],
        "diagnoses": [{"name": "Chronic obstructive pulmonary disease", "chronic_condition_status": None}],
        "follow_up": [{"name": "Follow up with me in the office in 4-5 days"}],
    }
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed["medical_history"] == ["COPD", "bronchospasm"]
    assert fixed["diagnoses"] == ["Chronic obstructive pulmonary disease"]
    assert fixed["follow_up"] == ["Follow up with me in the office in 4-5 days"]
    ExtractedNote.model_validate({**ExtractedNote().model_dump(), **fixed})


def test_dict_without_name_key_is_joined():
    data = {"medications": [{"drug": "metformin", "dose": "500mg"}]}
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed["medications"] == ["drug: metformin, dose: 500mg"]


def test_null_list_field_becomes_empty_list_not_none():
    # observed verbatim: the model returned "allergies": null instead of [].
    data = {"allergies": None}
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed["allergies"] == []
    ExtractedNote.model_validate({**ExtractedNote().model_dump(), **fixed})


def test_list_wrapped_scalar_string_is_joined():
    # observed verbatim: a Symptom sub-field ("associated_symptoms") that
    # must be one string came back as a list.
    data = {"symptoms": [{"name": "cough", "associated_symptoms": ["respiratory secretions"]}]}
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed["symptoms"][0]["associated_symptoms"] == "respiratory secretions"
    ExtractedNote.model_validate({**ExtractedNote().model_dump(), **fixed})


def test_nested_symptom_list_recurses():
    data = {"symptoms": [{"name": "chest pain", "duration": ["2 days"]}]}
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed["symptoms"][0]["duration"] == "2 days"


def test_well_formed_data_is_left_unchanged():
    extracted = ExtractedNote(
        chief_complaint="chest pain",
        symptoms=[Symptom(name="chest pain", duration="2 days")],
        medications=["aspirin 81mg daily"],
    )
    data = extracted.model_dump()
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed == data


def test_shared_helper_also_protects_consistency_agent_schema():
    # this file's whole design point (see its module docstring) is one shared
    # helper for every agent that needs structured output -- verify the
    # coercion generalizes to a completely different model, not just ExtractedNote.
    data = {"statement_a": ["chest pain resolved"], "statement_b": "still tender", "explanation": "e", "severity": "low"}
    fixed = _coerce_to_schema_shape(data, ConsistencyFinding)
    assert fixed["statement_a"] == "chest pain resolved"
    ConsistencyFinding.model_validate(fixed)


def test_non_dict_input_passed_through():
    assert _coerce_to_schema_shape(None, ExtractedNote) is None


def test_bare_dict_where_string_list_expected_is_converted_to_key_value_items():
    # observed verbatim during the §23/§24/§25 45-note reseed (note_43): the model
    # returned a bare object, not a list, for both of these fields -- this is what
    # caused a full extraction failure (all 3 retries exhausted) before this fix.
    data = {
        "review_of_systems": {"General": "No fevers, chills, or swollen lymph nodes."},
        "vitals": {"Blood pressure": "*", "Respiratory rate": "*"},
    }
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed["review_of_systems"] == ["General: No fevers, chills, or swollen lymph nodes."]
    assert fixed["vitals"] == ["Blood pressure: *", "Respiratory rate: *"]
    ExtractedNote.model_validate({**ExtractedNote().model_dump(), **fixed})


def test_literal_string_none_on_a_scalar_field_becomes_real_null():
    # observed verbatim during the same reseed (note_42): "return_precautions": "None"
    # (the word, as a JSON string) instead of JSON null.
    data = {"return_precautions": "None", "chronic_condition_status": "n/a", "discharge_condition": "NULL"}
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed["return_precautions"] is None
    assert fixed["chronic_condition_status"] is None
    assert fixed["discharge_condition"] is None
    ExtractedNote.model_validate({**ExtractedNote().model_dump(), **fixed})


def test_real_string_that_merely_contains_none_like_word_is_not_touched():
    # guard against over-matching: only an EXACT null-like token should be coerced,
    # not any string that happens to contain one of those words as a substring.
    data = {"chronic_condition_status": "none reported by patient, though family history positive"}
    fixed = _coerce_to_schema_shape(data, ExtractedNote)
    assert fixed["chronic_condition_status"] == "none reported by patient, though family history positive"
