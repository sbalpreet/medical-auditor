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
from typing import get_args, get_origin

from langchain_core.messages import BaseMessage, HumanMessage, SystemMessage
from pydantic import BaseModel, ValidationError

from src.config import call_model, get_llm

_NONE_TYPE = type(None)

# Words a small local model sometimes writes as the literal STRING value of a
# field instead of using real JSON null -- observed verbatim: "return_precautions":
# "None" (docs/LEARNING_LOG.md #26). Lowercased/stripped before comparing.
_NULL_LIKE_STRINGS = {"none", "null", "n/a", "na"}


def _is_string_scalar(annotation) -> bool:
    """True for `str` and `str | None` fields -- everywhere the schema wants one bare string."""
    if annotation is str:
        return True
    args = get_args(annotation)
    return bool(args) and set(args) == {str, _NONE_TYPE}


def _flatten_to_string(item) -> str:
    """Turn one wrongly-shaped list/dict item into the plain string it should have been."""
    if isinstance(item, str):
        return item
    if isinstance(item, dict):
        # small local models like this project's Ollama llama3.2:3b sometimes wrap a plain
        # string in an object anyway (e.g. {"name": "COPD"}) despite an explicit prompt rule
        # against it -- see docs/LEARNING_LOG.md #22/#23. Prefer a "name" key if present
        # (the model's most common wrapping pattern); otherwise join whatever keys it did use.
        if isinstance(item.get("name"), str):
            return item["name"]
        return ", ".join(f"{k}: {v}" for k, v in item.items() if v is not None)
    return str(item)


def _coerce_to_schema_shape(data, model_cls: type[BaseModel]):
    """
    Deterministically repair the shape mistakes this project has actually observed a small
    local model make on real notes (docs/LEARNING_LOG.md #22/#23/#26): wrapping a plain
    string in an object where the schema wants a bare string, returning a bare object where
    a LIST of strings was wanted (e.g. "review_of_systems": {"General": "..."} instead of
    ["General: ..."]), returning null on a list field instead of an empty list, using the
    literal word "None"/"null"/"N/A" as a string value instead of real JSON null, and the
    reverse mistake -- a list where a single string was wanted. Doing this here, before
    pydantic ever sees the data, avoids burning a slow retry round-trip (150-200s+ per call
    on this project's local hardware, see #14) re-asking for something a rule can just fix --
    the same "let deterministic code handle what an LLM keeps getting wrong" principle behind
    rules_engine.py's whole design (see LEARNING_LOG #0), applied to output repair instead
    of decision-making. Written generically against model_cls's own field types (not a
    hardcoded list of field names) so it keeps working as ExtractedNote grows new fields,
    and so consistency_agent.py's ConsistencyCheckResult/ConsistencyFinding get the same
    protection for free, per this file's "one shared helper" design.

    Anything NOT one of these shapes is left alone and still fails validation normally,
    falling through to the existing repair-prompt retry below.
    """
    if not isinstance(data, dict):
        return data

    for field_name, field_info in model_cls.model_fields.items():
        if field_name not in data:
            continue
        value = data[field_name]
        annotation = field_info.annotation
        origin = get_origin(annotation)
        args = get_args(annotation)

        if origin is list and len(args) == 1 and isinstance(args[0], type) and issubclass(args[0], BaseModel):
            # a list of nested models, e.g. ExtractedNote.symptoms: list[Symptom] -- recurse
            # into each item so the same fixes apply inside nested objects too.
            if value is None:
                data[field_name] = []
            elif isinstance(value, list):
                data[field_name] = [_coerce_to_schema_shape(item, args[0]) for item in value]
            continue

        if origin is list and args == (str,):
            if value is None:
                data[field_name] = []
            elif isinstance(value, dict):
                # a bare object where a list of strings was wanted, e.g. real output seen
                # on note_43: "vitals": {"Blood pressure": "...", "Respiratory rate": "..."}
                # -- one list item per key, same "fold into one string" shape the prompt
                # already asks for on each individual list item.
                data[field_name] = [f"{k}: {v}" for k, v in value.items() if v is not None]
            elif isinstance(value, list):
                data[field_name] = [_flatten_to_string(item) for item in value]
            continue

        if _is_string_scalar(annotation):
            if isinstance(value, list):
                # the reverse mistake: a one-or-more-item list where a single string was wanted.
                data[field_name] = ", ".join(_flatten_to_string(v) for v in value) if value else None
            elif isinstance(value, str) and value.strip().lower() in _NULL_LIKE_STRINGS:
                data[field_name] = None

    return data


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
            data = _coerce_to_schema_shape(data, model_cls)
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
