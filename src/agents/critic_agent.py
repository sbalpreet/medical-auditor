"""
Critic Agent (Phase 3).

Job: reconcile the Compliance Agent's score with the Consistency Agent's
contradiction findings into one final risk_level, with a plain-English
explanation of any override.

Zero LLM calls, on purpose -- same reasoning as rules_engine.py. By the
time this runs, both upstream agents have already done their jobs
(deterministic scoring, and a *contained* LLM judgment call for
contradictions -- see consistency_agent.py's docstring for why that one
gets an LLM and this one doesn't). Combining their outputs into a final
decision is itself another decision, and we already know from the base
paper what happens when you hand a decision to an LLM: it becomes
sensitive to phrasing. A fixed, explainable override table is the
opposite of that -- given the same inputs, it always produces the same
output, and every override can be traced to a specific rule.
"""
from __future__ import annotations

from src.rules_engine import risk_level_for
from src.schemas import ConsistencyFinding

# Higher number = more severe. Used to compare risk levels ("is X worse than Y")
# without a chain of if/elif on string values.
_RISK_RANK = {"LOW": 0, "MEDIUM": 1, "HIGH": 2}


def decide(compliance_score: float, consistency_findings: list[ConsistencyFinding]) -> tuple[str, list[str]]:
    """
    Returns (final_risk_level, critic_notes).

    Starting point: the risk level the compliance score alone would imply
    (rules_engine.risk_level_for). Then, for each contradiction found,
    apply a fixed override:
      - a HIGH-severity contradiction forces risk to at least HIGH
      - a MEDIUM-severity contradiction forces risk to at least MEDIUM
      - LOW-severity contradictions are recorded but never escalate risk
        on their own (they're worth a reviewer's attention, not an alarm)

    Risk can only move UP from what the score implies, never down --
    a contradiction is never a reason to consider a note MORE compliant
    than the deterministic rule engine already found it to be.
    """
    risk_level = risk_level_for(compliance_score)
    critic_notes: list[str] = []

    # Escalation table: which ConsistencyFinding.severity forces which minimum risk_level.
    escalation_floor = {"high": "HIGH", "medium": "MEDIUM"}

    for finding in consistency_findings:
        floor = escalation_floor.get(finding.severity)
        if floor is None:
            continue  # "low" severity contradictions don't escalate risk
        if _RISK_RANK[floor] > _RISK_RANK[risk_level]:
            critic_notes.append(
                f"Risk escalated to {floor} due to a {finding.severity}-severity contradiction: "
                f"\"{finding.statement_a}\" vs \"{finding.statement_b}\" -- {finding.explanation}"
            )
            risk_level = floor

    return risk_level, critic_notes
