"""
DeepEval metrics for this project, specifically.

Not the built-in FaithfulnessMetric/HallucinationMetric (those are tuned
for a generic RAG chatbot's input/output/retrieval-context shape, which
doesn't quite match this project's data). Instead, both metrics below use
GEval -- DeepEval's "LLM judges against a plain-English rubric" metric --
because it's simple to point directly at exactly what this project needs
verified, using the project's own local model as the judge (see model.py).

GEval itself is still an LLM call, with everything that implies about
reliability (see docs/LEARNING_LOG.md) -- an evaluation metric is not
magically more trustworthy than the thing it's evaluating just because
it's labeled "evaluation." That's WHY these two metrics exist here rather
than being trusted implicitly: they're a second opinion, useful for
surfacing patterns across many findings, not an oracle.
"""
from __future__ import annotations

from deepeval.metrics import GEval
from deepeval.test_case import LLMTestCase, LLMTestCaseParams

from src.evaluation.model import ProjectLLM
from src.schemas import ComplianceFinding, ConsistencyFinding, EvidenceRecord

_judge = ProjectLLM(temperature=0.0)


def evidence_faithfulness_metric() -> GEval:
    """
    Does the Evidence Agent's retrieved passage actually support the
    finding it's attached to? evidence_agent.py already computes a cosine
    similarity score for this, but similarity is a PROXY for relevance,
    not a direct check of "does this passage actually justify this
    specific claim" -- a passage can be topically similar without
    actually supporting the claim. This metric checks the thing the
    similarity score can only approximate.
    """
    return GEval(
        name="Evidence Faithfulness",
        criteria=(
            "Determine whether the 'Retrieved passage' genuinely supports and justifies the "
            "'Finding' as a real documentation requirement. The passage does not need to use "
            "identical wording, but it must actually be ABOUT the same requirement -- not just "
            "share topical similarity with the finding."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=_judge,
        threshold=0.5,
    )


def consistency_validity_metric() -> GEval:
    """
    Is a Consistency Agent finding an ACTUAL contradiction, not just two
    real, grounded quotes that got mischaracterized as contradicting each
    other? This directly targets the exact false-positive failure mode
    documented in docs/LEARNING_LOG.md §15 (a note where "ACS is high on
    the differential" and "likely angina, rule out ACS" were wrongly
    flagged as contradictory -- normal diagnostic narrowing, not a
    contradiction). The rubric below explicitly names that failure
    pattern, because it's the one this project has concrete evidence the
    local model actually makes.
    """
    return GEval(
        name="Consistency Validity",
        criteria=(
            "Determine whether 'Statement B' genuinely contradicts 'Statement A', such that "
            "both CANNOT be true about the patient's condition at the same time. "
            "IMPORTANT: narrowing a differential diagnosis (mentioning a concern, then later "
            "favoring one specific diagnosis while still investigating/ruling out the others) "
            "is NORMAL clinical reasoning, NOT a contradiction -- do not count it as one. "
            "Only a genuine logical incompatibility between the two statements counts."
        ),
        evaluation_params=[LLMTestCaseParams.INPUT, LLMTestCaseParams.ACTUAL_OUTPUT],
        model=_judge,
        threshold=0.5,
    )


def evaluate_evidence(finding: ComplianceFinding, evidence: EvidenceRecord) -> GEval:
    metric = evidence_faithfulness_metric()
    test_case = LLMTestCase(
        input=f"Finding: {finding.missing_item}",
        actual_output=f"Retrieved passage: {evidence.retrieved_passage}",
    )
    metric.measure(test_case)
    return metric


def evaluate_consistency_finding(finding: ConsistencyFinding) -> GEval:
    metric = consistency_validity_metric()
    test_case = LLMTestCase(
        input=f"Statement A: {finding.statement_a}\nStatement B: {finding.statement_b}",
        actual_output=f"Claimed contradiction ({finding.severity} severity): {finding.explanation}",
    )
    metric.measure(test_case)
    return metric
