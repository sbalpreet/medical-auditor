"""
Triage (Phase 5): decides whether an audit needs a human reviewer, and why.

No LLM call, no new signal -- this only SYNTHESIZES signals every earlier
agent already produced into one flag + a reasons list. That's deliberate:
"should a human look at this" is exactly the kind of decision this project
has argued, agent after agent, should be deterministic and explainable
rather than another judgment call. The reasons list matters as much as
the boolean -- a reviewer opening a flagged audit should immediately see
WHY it was flagged (high risk? a contradiction? a rule/ML disagreement?),
not have to reverse-engineer it from the raw report.
"""
from __future__ import annotations

from src.schemas import ConsistencyFinding


def needs_review(
    risk_level: str,
    critic_notes: list[str],
    consistency_findings: list[ConsistencyFinding],
    ml_predicted_risk: str | None,
) -> tuple[bool, list[str]]:
    """
    Returns (human_review_required, reasons). Every rule below is a
    provisional default, same as risk_level_for()'s thresholds -- exactly
    the kind of thing Phase 5's real feedback data should validate: are
    these actually the cases where a human reviewer disagrees with the
    system, or is the system flagging too much (reviewer fatigue) or too
    little (missed errors)?
    """
    reasons: list[str] = []

    if risk_level == "HIGH":
        reasons.append("Risk level is HIGH.")

    if critic_notes:
        reasons.append("The Critic Agent escalated risk based on a contradiction -- verify the escalation is warranted (see docs/LEARNING_LOG.md, section 15, for a known false-positive pattern).")

    if any(f.severity == "high" for f in consistency_findings):
        reasons.append("A high-severity contradiction was found -- review the quoted statements directly.")

    if ml_predicted_risk is not None and ml_predicted_risk != risk_level:
        reasons.append(f"Rule-based risk ({risk_level}) and ML-predicted risk ({ml_predicted_risk}) disagree.")

    return bool(reasons), reasons
