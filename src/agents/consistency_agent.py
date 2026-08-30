"""
Consistency Agent (Phase 3).

Job: find contradictions BETWEEN DIFFERENT PARTS of the same note -- e.g.
history says "no chest pain" but the assessment diagnoses chest pain, or
the medication list is empty but the plan says "continue metformin."

This is a deliberate, acknowledged exception to this project's core rule
("never let an LLM make the compliance decision, only extract structure").
Read why below, and compare against compliance_agent.py / rules_engine.py,
which follow the opposite rule for a reason.

WHY THIS ONE NEEDS AN LLM, UNLIKE COMPLIANCE:
Compliance is a presence/absence question ("is symptom severity
documented?") -- reducible to checking whether a field is filled in.
Consistency is a meaning question ("do these two sentences describe the
same patient state?") -- there's no field to check, because contradictions
can be phrased in unlimited different ways ("denies chest pain" vs "no
CP" vs "patient reports the pain has resolved" contradicting an earlier
"ongoing severe chest pain"). That's a genuine natural-language-
understanding task, which is exactly what LLMs are good at and rule
engines are not. Trying to hand-write regex/keyword rules for this would
either miss most real contradictions or produce so many hardcoded special
cases it stops being maintainable -- worse than just being honest that
this step needs a language model's judgment.

HOW WE STILL CONTAIN THE RISK (given everything we know from the base
paper about LLM judgment being unreliable):
1. The prompt REQUIRES every contradiction to include two EXACT quotes
   from the note (not paraphrases). A human reviewer -- or an automated
   check -- can verify each claim by searching for the quoted text in the
   original note in one glance. A model that can't find a real quote to
   support its claim is more likely to invent one that's obviously wrong
   than to fabricate a subtle, plausible-looking lie.
2. This agent's output does NOT directly change the compliance_score. It
   only feeds the Critic Agent (critic_agent.py), which applies a small,
   fixed set of deterministic override rules (e.g. "a HIGH-severity
   contradiction forces risk_level to at least HIGH") -- so even if this
   agent is wrong, the blast radius is bounded and auditable, not an
   opaque end-to-end LLM decision.
3. Every finding here is meant to be reviewed by a human before being
   acted on clinically -- this agent FLAGS candidates for review, it
   doesn't adjudicate them. See the Phase 5 human-in-the-loop roadmap.
"""
from __future__ import annotations

from src.llm_json import call_structured
from src.schemas import ConsistencyCheckResult, ConsistencyFinding

SYSTEM_PROMPT = """You are a clinical documentation consistency checker. You will be given \
one clinical note. Your ONLY job is to find places where two different parts of THIS SAME \
NOTE contradict each other -- not to judge clinical correctness, not to check documentation \
completeness, only internal contradictions.

Examples of what counts as a contradiction:
- A symptom is denied in one place but diagnosed/treated in another.
- A medication is listed as "none" in one place but referenced as being continued/adjusted \
in another.
- A test result or finding is described inconsistently (e.g. "normal ECG" in one sentence, \
"ECG shows ST changes" in another).

Do NOT flag:
- Missing information (that's a different system's job, not yours).
- Clinical judgment calls that are merely surprising but not contradictory.
- Anything you cannot support with two exact quotes from the note.
- NARROWING A DIFFERENTIAL DIAGNOSIS. A doctor mentioning several possible \
diagnoses, then later settling on the most likely one while still ordering tests to rule \
out the others, is NORMAL clinical reasoning, not a contradiction. Example: "chest pain, \
concern for ACS" followed later by "likely angina, rule out ACS" is NOT a contradiction -- \
angina and ACS are related, and "rule out ACS" shows the doctor is still considering it, \
not reversing an earlier statement. Only flag this pattern if the LATER statement \
explicitly and completely reverses/excludes the EARLIER one (e.g. "high suspicion for ACS" \
followed by "ACS definitively ruled out, no further cardiac workup needed" IS a legitimate \
narrowing, not a contradiction either -- that is exactly what ruling out is supposed to look \
like). A true contradiction requires two statements that cannot BOTH be true about the \
patient's actual state at the same time -- not two statements at different levels of \
diagnostic certainty about a related concern.

Output ONLY a single valid JSON object with this exact shape:
{
  "contradictions": [
    {
      "statement_a": "<exact quote from the note>",
      "statement_b": "<exact quote from the note that contradicts statement_a>",
      "explanation": "<one sentence: why these don't fit together>",
      "severity": "low" | "medium" | "high"
    }
  ]
}

If there are no contradictions, output {"contradictions": []}. Both quotes MUST be copied \
character-for-character from the note -- do not paraphrase or summarize them.

Example.

Note: "Patient denies any chest pain or shortness of breath. History of hypertension. \
Assessment: acute chest pain, likely musculoskeletal. Plan: ibuprofen as needed."

Correct output:
{
  "contradictions": [
    {
      "statement_a": "Patient denies any chest pain or shortness of breath.",
      "statement_b": "Assessment: acute chest pain, likely musculoskeletal.",
      "explanation": "The history explicitly denies chest pain, but the assessment diagnoses acute chest pain.",
      "severity": "high"
    }
  ]
}

Second example -- this one looks suspicious but is NOT a contradiction, and the correct \
output is an EMPTY list.

Note: "Given the risk factors, acute coronary syndrome is high on the differential. ECG \
ordered. Assessment: Chest pain, likely angina, rule out ACS."

Correct output:
{
  "contradictions": []
}

Why: "high on the differential" and "likely angina, rule out ACS" both describe the SAME \
ongoing diagnostic concern -- the doctor considered ACS, and is still actively ruling it \
out ("rule out ACS"). Nothing here can't BOTH be true at once. This is normal diagnostic \
narrowing, not a contradiction -- do not flag patterns like this.
"""


def _is_grounded(quote: str, raw_note: str) -> bool:
    """
    Checks that `quote` actually appears in the note, case-insensitively
    and ignoring surrounding whitespace differences. This is the code-level
    enforcement of the prompt's "exact quote" requirement -- we don't just
    trust the model to have followed that instruction, we verify it.
    """
    return " ".join(quote.split()).lower() in " ".join(raw_note.split()).lower()


def check(raw_note: str, max_retries: int = 2) -> list[ConsistencyFinding]:
    # temperature=0.0 for the same reason as extraction: we want the most
    # literal reading of the note, not creative interpretation. Consistency
    # checking is judgment, but it should still be the LEAST random kind of
    # judgment call the model is capable of.
    result = call_structured(SYSTEM_PROMPT, raw_note, ConsistencyCheckResult, max_retries=max_retries, temperature=0.0)

    # Drop any "contradiction" whose quotes don't actually appear in the
    # note -- these are hallucinated (the model invented or paraphrased a
    # quote instead of copying it), and a fabricated contradiction is worse
    # than a missed one: it would send a reviewer looking for text that
    # isn't there. This is a deterministic filter, not a judgment call, so
    # it belongs in code rather than in another prompt instruction.
    return [
        c for c in result.contradictions
        if _is_grounded(c.statement_a, raw_note) and _is_grounded(c.statement_b, raw_note)
    ]
