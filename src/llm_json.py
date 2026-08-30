"""
Shared "ask an LLM for structured JSON" helper.

Both the Extraction Agent and the Consistency Agent need the exact same
thing: send a prompt, get back a Pydantic model instance, and if the model
doesn't produce valid JSON on the first try, show it the error and ask
again. Rather than copy-paste that retry loop into every agent that needs
structured output, it lives here once. Adding a third agent that needs
structured output later means calling this function, not writing a new
retry loop.
"""
from __future__ import annotations

import json
import re

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from src.config import call_model, get_llm


class StructuredOutputError(RuntimeError):
    """Raised when the LLM never produced valid, schema-matching JSON, even after retries."""
    pass


def _extract_json_block(text: str) -> str:
    """
    Models often wrap JSON in markdown fences (```json ... ```) or add a
    stray sentence before/after it even when told not to. This strips
    fences, then grabs everything between the first "{" and the last "}"
    -- simple, and correct as long as the model's extra text doesn't
    itself contain braces (true for every failure mode we've seen so far).
    """
    text = re.sub(r"^```(json)?|```$", "", text.strip(), flags=re.MULTILINE).strip()
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise StructuredOutputError(f"No JSON object found in model output: {text[:300]!r}")
    return text[start : end + 1]


def call_structured(
    system_prompt: str,
    user_message: str,
    model_cls: type[BaseModel],
    max_retries: int = 2,
    temperature: float = 0.0,
) -> BaseModel:
    """
    Send `user_message` to the LLM (with `system_prompt` as instructions),
    and parse the reply as JSON matching `model_cls`. On failure, feed the
    model its own broken output plus the exact parser/validation error and
    ask again -- this is "reflection prompting" / a repair loop, see
    docs/LEARNING_LOG.md for why it matters more with small local models
    than with large hosted ones.
    """
    llm = get_llm(temperature=temperature)
    messages: list[BaseMessage] = [SystemMessage(content=system_prompt), HumanMessage(content=user_message)]

    last_error: Exception | None = None
    for _attempt in range(max_retries + 1):
        # call_model() (see config.py) handles local-GPU concurrency + transient
        # transport-failure retry; this loop's own retry is for BAD CONTENT
        # (invalid JSON), a completely different failure mode -- see the
        # docstring on call_model() and the one on this function.
        response = call_model(lambda: llm.invoke(messages))
        raw = response.content if isinstance(response.content, str) else str(response.content)

        try:
            data = json.loads(_extract_json_block(raw))
            return model_cls.model_validate(data)
        except (json.JSONDecodeError, ValidationError, StructuredOutputError) as e:
            last_error = e
            messages.append(HumanMessage(
                content=(
                    f"Your previous output was invalid: {e}\n\n"
                    f"Previous output was:\n{raw}\n\n"
                    "Return ONLY a corrected JSON object matching the schema you were given "
                    "originally, with the actual content filled in -- not a schema or type "
                    "definition."
                )
            ))

    raise StructuredOutputError(f"Failed to get valid structured output after {max_retries + 1} attempts: {last_error}")
