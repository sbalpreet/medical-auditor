"""
Shared feature schema for the ML risk model.

Both training (dataset.py) and inference (src/agents/ml_risk_agent.py)
must build EXACTLY the same feature vector, in the same order, from an
audit's outputs -- if they ever drifted apart, the trained model's learned
coefficients would silently get applied to the wrong columns. No error,
just wrong predictions. Defining the feature list and the extraction
function once, here, and importing it everywhere else, is the same
"one source of truth" principle behind rules_engine.compliance_score_from()
(see that function's docstring for the bug that taught us to do this).
"""
from __future__ import annotations

from src.rules_engine import AUTOMATION_MAP, _HPI_AUTOMATED_IDS, load_rules
from src.schemas import ComplianceFinding, ConsistencyFinding, SectionScore

# Section names come from the rule set itself, not hardcoded -- if a rule
# is ever added/removed from AUTOMATION_MAP, this file (and the feature
# vector it builds) updates automatically, no edit needed here.
#
# Phase 6 (docs/LEARNING_LOG.md #22): compliance_rules_full.csv has 187
# rows, many sharing a section name (e.g. 10 different HPI rules) -- using
# every row's section, undeduplicated, would produce duplicate feature
# columns. Restricted to the AUTOMATED rule subset (deduplicated) instead,
# so the feature space matches what evaluate() can actually populate on a
# given note, same reasoning as always: don't feed the model a column that
# can never carry real signal.
_automated_ids = set(AUTOMATION_MAP) | _HPI_AUTOMATED_IDS | {"DQ-DONOTUSE-001"}
_SECTION_NAMES = sorted({rule["section"] for rule in load_rules() if rule["rule_id"] in _automated_ids})

FEATURE_NAMES = [
    "documentation_completeness",
    "evidence_quality",
    "n_findings_low",
    "n_findings_medium",
    "n_findings_high",
    "n_consistency_low",
    "n_consistency_medium",
    "n_consistency_high",
    *[f"section_completeness::{name}" for name in _SECTION_NAMES],
]


def _count_by_severity(items: list, severity: str) -> int:
    return sum(1 for item in items if item.severity == severity)


def build_feature_vector(
    documentation_completeness: float,
    evidence_quality: float,
    findings: list[ComplianceFinding],
    consistency_findings: list[ConsistencyFinding],
    section_scores: list[SectionScore],
) -> list[float]:
    """
    Turn one audit's outputs into the numeric feature vector the ML model
    consumes, in the exact order FEATURE_NAMES declares. Every value here
    is something the pipeline ALREADY computed deterministically (or via
    the Evidence/Consistency agents) by the time an audit finishes -- the
    ML model isn't given anything new, it's learning a pattern over
    signals that already exist, which is the whole point: can a learned
    non-linear combination of these signals predict risk better than the
    fixed hand-picked weights in compliance_score_from() and
    critic_agent.decide()?
    """
    section_completeness = {s.section: s.completeness for s in section_scores}

    return [
        documentation_completeness,
        evidence_quality,
        _count_by_severity(findings, "low"),
        _count_by_severity(findings, "medium"),
        _count_by_severity(findings, "high"),
        _count_by_severity(consistency_findings, "low"),
        _count_by_severity(consistency_findings, "medium"),
        _count_by_severity(consistency_findings, "high"),
        *[section_completeness.get(name, 0.0) for name in _SECTION_NAMES],
    ]
