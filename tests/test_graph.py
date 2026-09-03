"""
Regression tests for graph.py's node-level error handling. No LLM calls --
extraction_agent.extract() / consistency_agent.check() are monkeypatched to
raise, the same fast no-network approach as the rest of this test suite.

Written after a real Internal Server Error a user hit through the live
dashboard: extract_node/consistency_node only caught StructuredOutputError
(the LLM responding with bad CONTENT), not the LLM call itself failing
outright (a connection reset, a crashed Ollama runner -- config.py's
call_model() docstring documents this as a real, observed failure mode on
this project's local hardware). That gap meant a transient failure crashed
the whole request as a raw, unhandled exception instead of degrading the
way these two nodes are explicitly designed to.
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.agents import consistency_agent, extraction_agent
from src.graph import consistency_node, extract_node


def test_extract_node_converts_a_raw_llm_call_failure_into_a_fatal_error(monkeypatch):
    def boom(note_text, max_retries=2):
        raise ConnectionError("simulated Ollama connection reset")

    monkeypatch.setattr(extraction_agent, "extract", boom)
    result = extract_node({"raw_note": "some note text"})
    assert "error" in result
    assert "extraction_failed" in result["error"]


def test_consistency_node_degrades_gracefully_on_a_raw_llm_call_failure(monkeypatch):
    def boom(raw_note):
        raise ConnectionError("simulated Ollama connection reset")

    monkeypatch.setattr(consistency_agent, "check", boom)
    result = consistency_node({"raw_note": "some note text"})
    assert result["consistency_findings"] == []
    assert "consistency_error" in result
