"""
Fast, no-LLM-call tests for extraction_agent.py's grounding check
(docs/LEARNING_LOG.md #24) -- same "test against a bug you actually saw"
discipline as test_llm_json.py. The COPD note and hallucinated phrase below
are the exact real ones that failed twice in a row against two different
prompt fixes before this deterministic check was built.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents.extraction_agent import _drop_ungrounded_fields, _is_grounded
from src.schemas import ExtractedNote

COPD_NOTE = (
    "A 67-year-old male with COPD and history of bronchospasm presents with a 3-day "
    "history of increased cough, respiratory secretions, wheezing, and shortness of "
    "breath. He denied fever, diaphoresis, nausea, chest pain or other systemic "
    "symptoms. DISCHARGE CONDITION: Guarded. To follow up with me in the office in "
    "4-5 days."
)


def test_hallucinated_phrase_with_no_real_overlap_is_not_grounded():
    # this exact phrase leaked from a few-shot example on this exact note, twice,
    # across two differently-worded prompt fixes -- see LEARNING_LOG #24.
    hallucinated = "return immediately if increasing redness, drainage, or fever"
    assert not _is_grounded(hallucinated, COPD_NOTE)


def test_genuinely_extracted_phrase_is_grounded():
    assert _is_grounded("Discharge condition: Guarded", COPD_NOTE)


def test_phrase_with_no_significant_words_is_not_punished():
    # "for now" has no word longer than 3 letters that isn't a stopword --
    # nothing specific enough to check, so it should pass by default rather
    # than fail for having nothing to match against.
    assert _is_grounded("for now", COPD_NOTE)


def test_word_present_only_via_negation_still_counts_as_grounded_a_known_limitation():
    # documented limitation: "fever" is literally in the note (as "denied fever"),
    # so a phrase built mostly around that one word still passes even though the
    # note is saying the opposite. This test pins that known blind spot down so a
    # future change to the heuristic doesn't silently alter it.
    assert _is_grounded("fever", COPD_NOTE)


def test_drop_ungrounded_fields_removes_only_the_hallucinated_one():
    extracted = ExtractedNote(
        discharge_condition="Guarded",
        return_precautions="return immediately if increasing redness, drainage, or fever",
    )
    fixed = _drop_ungrounded_fields(extracted, COPD_NOTE)
    assert fixed.discharge_condition == "Guarded"   # grounded -- kept
    assert fixed.return_precautions is None          # not grounded -- dropped


def test_drop_ungrounded_fields_is_a_noop_when_nothing_needs_dropping():
    extracted = ExtractedNote(discharge_condition="Guarded")
    fixed = _drop_ungrounded_fields(extracted, COPD_NOTE)
    assert fixed == extracted
