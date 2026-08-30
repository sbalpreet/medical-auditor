"""
Documentation Compliance Agent.

Deliberately split into two halves that never mix:

1. `evaluate()` (in rules_engine.py) — deterministic, LLM-free. This is
   the part that decides pass/fail per section. Auditable, unit-testable,
   reproducible given the same ExtractedNote every time. This module just
   imports it (see graph.py for where it's actually called).

2. `narrate()` below — an LLM call that only PHRASES the already-decided
   findings into a short auditor-style paragraph. It cannot change the
   score or add/remove findings; it just writes about them. This is the
   direct answer to the base paper's central failure mode (an LLM whose
   judgment shifts with prompt framing / semantic triggers): here the LLM
   never touches the decision, only the write-up.
"""
from __future__ import annotations

from langchain_core.messages import HumanMessage, SystemMessage

from src.config import call_model, get_llm
from src.schemas import ComplianceFinding

# temperature=0.2 in narrate() below (vs 0.0 in extraction_agent.py): a
# little randomness is fine here because narrate() only affects wording,
# not the numbers or the findings list -- there's no "wrong answer" to
# drift away from the way there is for structured extraction.
NARRATE_SYSTEM_PROMPT = """You are a medical documentation auditor writing a short summary \
for a physician. You will be given a compliance score, risk level, and a list of missing \
documentation items that were already determined by a rule engine — you must NOT change, \
soften, or add to these findings. Write 3-5 sentences, professional and specific, explaining \
what is missing and why it matters for documentation quality. Do not invent clinical details \
that are not in the findings list."""


def narrate(compliance_score: float, risk_level: str, findings: list[ComplianceFinding]) -> str:
    # Fast path: nothing to say an LLM call would add value to, so skip it
    # entirely -- saves latency/cost and removes one more chance for an
    # LLM call to go wrong for a case that has an obvious right answer.
    if not findings:
        return "Documentation is complete across all reviewed sections. No missing elements identified."

    # Build a plain-text version of the findings for the prompt. The LLM
    # only ever sees this summary, never the raw note or the rule engine's
    # internals -- it has no way to invent a finding that isn't in this list.
    findings_text = "\n".join(f"- [{f.severity.upper()}] {f.section}: {f.missing_item}" for f in findings)
    prompt = (
        f"Compliance score: {compliance_score}/100\nRisk level: {risk_level}\n\n"
        f"Missing documentation items:\n{findings_text}"
    )
    llm = get_llm(temperature=0.2)
    messages = [SystemMessage(content=NARRATE_SYSTEM_PROMPT), HumanMessage(content=prompt)]
    response = call_model(lambda: llm.invoke(messages))
    return response.content if isinstance(response.content, str) else str(response.content)
