"""
Adapts this project's own LLM (get_llm() from src/config.py) into
DeepEval's model interface, so evaluation metrics run against the SAME
local Ollama model (or Gemini, once deployed) the rest of the pipeline
uses -- no separate OpenAI API key required, which DeepEval's metrics
default to expecting.

Why this matters beyond convenience: an evaluation metric is only useful
if you can actually run it. Requiring a second paid API just to evaluate
a system meant to run on a hospital's local infrastructure (matching the
base paper's own EMR-integrated deployment) would undercut the whole
premise. Every metric in this project's evaluation harness runs on
whatever LLM_PROVIDER is already configured.
"""
from __future__ import annotations

from deepeval.models.base_model import DeepEvalBaseLLM

from src.config import call_model, get_llm


class ProjectLLM(DeepEvalBaseLLM):
    """DeepEval calls generate()/a_generate() with a single prompt string
    and expects a single response string back -- much simpler than the
    message-list interface LangChain chat models use, so this class's
    only real job is translating between the two."""

    def __init__(self, temperature: float = 0.0):
        self.temperature = temperature

    def load_model(self):
        return get_llm(temperature=self.temperature)

    def generate(self, prompt: str) -> str:
        llm = self.load_model()
        # Routed through call_model() (src/config.py) for the same reasons
        # every other LLM call in this project is: the concurrency lock and
        # transient-failure retry that made local Ollama runs reliable
        # apply here too -- evaluation calls are not exempt from the same
        # hardware constraints the rest of the pipeline has to work around.
        response = call_model(lambda: llm.invoke(prompt))
        return response.content if isinstance(response.content, str) else str(response.content)

    async def a_generate(self, prompt: str) -> str:
        # DeepEval supports async evaluation for throughput; this project
        # doesn't need that (evaluation runs are small, ad hoc), so this
        # just calls the sync path -- a real async implementation would
        # use llm.ainvoke() instead.
        return self.generate(prompt)

    def get_model_name(self) -> str:
        from src.config import LLM_PROVIDER, OLLAMA_MODEL, GEMINI_MODEL
        return OLLAMA_MODEL if LLM_PROVIDER == "ollama" else GEMINI_MODEL
