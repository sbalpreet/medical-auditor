"""
Coordinator Agent — LangGraph wiring.

Phase 4 graph:

                    ,-> extract -> compliance -> evidence -,           ,-> critic -,
    START -------->|                                        |-> [join] -            |-> finalize -> END
                    `-> consistency -----------------------,'          `-> ml_risk -'

`extract` and `consistency` both only need `raw_note`, which is available
the instant the graph starts -- so they run concurrently. Both `critic`
(rule-based reconciliation) and `ml_risk` (the trained model's prediction)
need the SAME two inputs -- `evidence`'s output and `consistency`'s output
-- so they both wait on that same join, then themselves run concurrently
with each other (neither depends on the other's output). `finalize` then
waits on both of THEM before assembling the final report. This is the
same fan-out/fan-in pattern from Phase 3, just one join deeper -- see
docs/LEARNING_LOG.md for the LangGraph join-syntax bug that Phase 3's
version of this graph taught (the fix is why every multi-predecessor
join below uses graph.add_edge([...], "node") with a LIST, never two
separate add_edge() calls into the same node).

What each node does, in one line:
  extract     -- LLM reads the note, produces structured ExtractedNote
  compliance  -- deterministic rules decide what's missing (no LLM)
  evidence    -- deterministic vector search grounds each finding in a guideline passage (no LLM)
  consistency -- LLM finds contradictions between different parts of the note (the one contained judgment call -- see consistency_agent.py)
  critic      -- deterministic reconciliation: combines the score with any contradictions into a final risk_level (no LLM)
  ml_risk     -- a trained classifier's independent risk prediction from the same features, for comparison against critic's rule-based one (no LLM; degrades to "no prediction" if no model has been trained yet)
  finalize    -- assembles the AuditReport, then one LLM call writes the summary paragraph

OBSERVABILITY: every node below is wrapped in @traceable (from the
`langsmith` SDK). This costs nothing when tracing isn't configured --
`@traceable` is a no-op wrapper unless the LANGCHAIN_TRACING_V2 env var is
set (see README.md / src/config.py) -- but once it IS set, every node
becomes a named, timed span in LangSmith, with any LLM calls made inside
it (extract, consistency, finalize's narrate) automatically nested
underneath as their own spans with token counts. That nesting is what
turns a LangSmith trace into exactly the "Agent | Avg Latency | Tokens |
Error Rate" table this project's write-up wants: group spans by node
name, aggregate. No extra instrumentation code needed beyond these
decorators -- LangChain's own chat model wrapper already reports
token/latency data for every call it makes.
"""
from __future__ import annotations

from typing import TypedDict

from langgraph.graph import StateGraph, START, END
from langsmith import traceable

from src.agents import consistency_agent, critic_agent, evidence_agent, extraction_agent, ml_risk_agent, report_agent
from src.llm_json import StructuredOutputError
from src.rules_engine import compliance_score_from, evaluate
from src.schemas import (
    AuditReport,
    ComplianceFinding,
    ConsistencyFinding,
    EvidenceRecord,
    ExtractedNote,
    SectionScore,
)


class AuditState(TypedDict, total=False):
    """
    The shared state every node reads from and writes into. LangGraph
    merges each node's returned dict into this one after every step --
    a node only needs to return the keys it's adding/changing, not the
    whole state.
    """
    note_id: str
    raw_note: str
    ingestion_method: str            # Phase 5+: how raw_note was obtained -- see src/ingestion.py
    ocr_used: bool                   # Phase 5+: True if any part of raw_note came from OCR
    extracted: ExtractedNote
    section_scores: list[SectionScore]
    findings: list[ComplianceFinding]
    documentation_completeness: float
    evidence: list[EvidenceRecord]
    evidence_quality: float
    consistency_findings: list[ConsistencyFinding]
    consistency_error: str          # set if the (LLM-based) consistency check itself failed -- see consistency_node
    risk_level: str
    critic_notes: list[str]
    ml_predicted_risk: str | None
    ml_risk_confidence: float | None
    ml_risk_note: str | None
    report: AuditReport
    error: str                      # set on a FATAL failure (extraction) -- every downstream node no-ops once this is set


@traceable(name="extract")
def extract_node(state: AuditState) -> AuditState:
    try:
        extracted = extraction_agent.extract(state["raw_note"])
        return {"extracted": extracted}
    except StructuredOutputError as e:
        # Extraction failing is fatal: nothing downstream has anything to
        # work with without structured data. "error" here is our version of
        # short-circuiting the graph -- every later node checks for it
        # first and no-ops if it's set, rather than LangGraph needing a
        # special "abort" primitive.
        return {"error": f"extraction_failed: {e}"}
    except Exception as e:  # noqa: BLE001 -- deliberately broad, see comment below
        # StructuredOutputError only covers the LLM responding with BAD
        # CONTENT (call_structured's retries exhausted on invalid JSON).
        # The other real failure mode this project has actually hit on
        # local Ollama is the call itself failing outright -- a connection
        # reset, a crashed runner subprocess -- even after call_model()'s
        # own transient-failure retries are exhausted (see config.py's
        # call_model() docstring). Without this, THAT kind of failure was
        # an unhandled exception that propagated all the way to the API
        # layer as a raw, generic "Internal Server Error" instead of a
        # clear message. Same fatal/short-circuit treatment either way --
        # extraction not completing is extraction not completing,
        # regardless of which way it failed.
        return {"error": f"extraction_failed (LLM call error, not a content/format issue): {e}"}


@traceable(name="compliance")
def compliance_node(state: AuditState) -> AuditState:
    if state.get("error"):
        return {}
    section_scores, findings, documentation_completeness = evaluate(state["extracted"], raw_note=state.get("raw_note"))
    return {
        "section_scores": section_scores,
        "findings": findings,
        "documentation_completeness": documentation_completeness,
    }


@traceable(name="evidence")
def evidence_node(state: AuditState) -> AuditState:
    if state.get("error"):
        return {}
    evidence, evidence_quality = evidence_agent.verify(state["findings"])
    return {"evidence": evidence, "evidence_quality": evidence_quality}


@traceable(name="consistency")
def consistency_node(state: AuditState) -> AuditState:
    if state.get("error"):
        return {}
    try:
        findings = consistency_agent.check(state["raw_note"])
        return {"consistency_findings": findings}
    except Exception as e:  # noqa: BLE001 -- deliberately broad, see extract_node's comment
        # Unlike extraction, a failed consistency check is NOT fatal --
        # it's a supplementary check, not something every downstream node
        # depends on. Degrade gracefully: proceed with zero contradictions
        # found, but leave a note explaining why, so the report doesn't
        # silently claim "no contradictions" when the truth is "we
        # couldn't check." finalize_node surfaces this via critic_notes.
        # Broadened past StructuredOutputError for the same reason as
        # extract_node: a raw LLM-call failure (connection reset, crashed
        # Ollama runner) shouldn't crash the whole request when this
        # branch is explicitly designed to degrade gracefully anyway.
        return {"consistency_findings": [], "consistency_error": str(e)}


@traceable(name="critic")
def critic_node(state: AuditState) -> AuditState:
    if state.get("error"):
        return {}
    compliance_score = compliance_score_from(state["documentation_completeness"], state["evidence_quality"])
    risk_level, critic_notes = critic_agent.decide(compliance_score, state["consistency_findings"])
    if state.get("consistency_error"):
        critic_notes.append(f"Consistency check unavailable for this run: {state['consistency_error']}")
    return {"risk_level": risk_level, "critic_notes": critic_notes}


@traceable(name="ml_risk")
def ml_risk_node(state: AuditState) -> AuditState:
    if state.get("error"):
        return {}
    predicted_risk, confidence, note = ml_risk_agent.predict(
        documentation_completeness=state["documentation_completeness"],
        evidence_quality=state["evidence_quality"],
        findings=state["findings"],
        consistency_findings=state["consistency_findings"],
        section_scores=state["section_scores"],
    )
    return {"ml_predicted_risk": predicted_risk, "ml_risk_confidence": confidence, "ml_risk_note": note}


@traceable(name="finalize")
def finalize_node(state: AuditState) -> AuditState:
    if state.get("error"):
        return {}
    report = report_agent.build_report(
        note_id=state["note_id"],
        raw_note=state["raw_note"],
        extracted=state["extracted"],
        section_scores=state["section_scores"],
        findings=state["findings"],
        documentation_completeness=state["documentation_completeness"],
        evidence=state["evidence"],
        evidence_quality=state["evidence_quality"],
        consistency_findings=state["consistency_findings"],
        risk_level=state["risk_level"],
        critic_notes=state["critic_notes"],
        ml_predicted_risk=state.get("ml_predicted_risk"),
        ml_risk_confidence=state.get("ml_risk_confidence"),
        ml_risk_note=state.get("ml_risk_note"),
        ingestion_method=state.get("ingestion_method", "plain_text"),
        ocr_used=state.get("ocr_used", False),
    )
    return {"report": report}


def build_graph():
    graph = StateGraph(AuditState)
    graph.add_node("extract", extract_node)
    graph.add_node("compliance", compliance_node)
    graph.add_node("evidence", evidence_node)
    graph.add_node("consistency", consistency_node)
    graph.add_node("critic", critic_node)
    graph.add_node("ml_risk", ml_risk_node)
    graph.add_node("finalize", finalize_node)

    # Fan-out: both branches start right after START, run concurrently.
    graph.add_edge(START, "extract")
    graph.add_edge(START, "consistency")

    # extract -> compliance -> evidence branch
    graph.add_edge("extract", "compliance")
    graph.add_edge("compliance", "evidence")

    # Fan-in: both critic and ml_risk wait for BOTH "evidence" and
    # "consistency" to finish (see the module docstring for the LangGraph
    # join-syntax bug this pattern -- a LIST of sources into one
    # add_edge() call -- was written to avoid).
    graph.add_edge(["evidence", "consistency"], "critic")
    graph.add_edge(["evidence", "consistency"], "ml_risk")

    # Fan-in again: finalize waits for BOTH critic and ml_risk.
    graph.add_edge(["critic", "ml_risk"], "finalize")

    graph.add_edge("finalize", END)
    return graph.compile()


# Compiling the graph does a validation pass over the node/edge structure,
# so we do it once and reuse the compiled object rather than recompiling
# on every request.
_compiled_graph = None


def get_graph():
    global _compiled_graph
    if _compiled_graph is None:
        _compiled_graph = build_graph()
    return _compiled_graph


@traceable(name="audit", run_type="chain")
def run_audit(note_id: str, raw_note: str, ingestion_method: str = "plain_text", ocr_used: bool = False) -> AuditState:
    """The root span for one full audit -- every node's @traceable span
    above nests under this one in LangSmith, giving one trace per audit
    with note_id visible at the top level, searchable/filterable in the
    LangSmith UI.

    ingestion_method/ocr_used are pure metadata, carried through unchanged
    to the final report (see finalize_node) -- nothing in the pipeline
    behaves differently based on where raw_note came from. Defaults match
    the original text-only call site (scripts/seed_dashboard.py and every
    existing caller), so this is backward compatible, not a breaking change."""
    return get_graph().invoke({
        "note_id": note_id,
        "raw_note": raw_note,
        "ingestion_method": ingestion_method,
        "ocr_used": ocr_used,
    })
