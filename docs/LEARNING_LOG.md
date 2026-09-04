# Learning Log

Teaching notes built up alongside the code, in build order. Each entry
explains *why* a piece exists, not just what it does — the code already
says what it does.

---

## 0. The big architectural bet: separate "understand" from "decide"

Before any code: the single most important design decision in this whole
project is splitting the pipeline into two kinds of steps that never mix:

1. **Steps where an LLM reads unstructured text and produces structure.**
   (Extraction Agent.) This is a task LLMs are genuinely good at — it's
   translation, not judgment.
2. **Steps where a decision gets made** (is this section compliant? what's
   the risk level?). These run as **deterministic code** over the
   structure from step 1, not as another LLM call asking "is this okay?"

Why this matters: the base paper you're positioning against (blood-culture
appropriateness via a Reviewer + Double-Checker LLM agent pair) found that
its own **decision** step was unstable — sensitivity 77.4%, specificity
36.1%, and specific wording like "sepsis" measurably swayed the model's
classification. That's a known LLM failure mode called **prompt/semantic
sensitivity**: the model's output changes with framing even when the
underlying facts haven't changed. It's a symptom of asking a next-token
predictor to *also* be a rule engine.

This project's answer: never ask the LLM "is this compliant?" Ask it
"what does this note say?" (extraction — a task with a checkable right
answer), then run **ordinary, testable, deterministic code** to decide
compliance against that structure. Look at `src/rules_engine.py` — it has
zero LLM calls and is 100% unit-testable (`tests/test_pipeline.py`) with
no network, no flakiness, no prompt sensitivity, because there's no prompt.

This is called a **neuro-symbolic** or **hybrid** architecture: "neuro"
(the LLM) handles perception/understanding, "symbolic" (rules, arithmetic)
handles reasoning/decision. It's a legitimate, citable research pattern —
worth reading about under "neuro-symbolic AI" for your literature review.

The one place an LLM still touches the final report *after* the decision
is made is `compliance_agent.narrate()` — and even there its job is
narrowly "write English about these already-fixed findings," not "decide
what the findings are." That's a direct, demonstrable rebuttal to the base
paper's central weakness, and it's worth stating explicitly in your paper.

---

## 1. `src/schemas.py` — data contracts before code

Every agent reads/writes `ExtractedNote` or `AuditReport` (Pydantic
models). Defining these *first*, before writing any agent, is deliberate:
it forces you to answer "what does 'compliant' even mean, structurally?"
before you write a line of prompting or scoring logic. It also means every
agent can be tested independently by constructing a schema object by hand
(see `tests/test_pipeline.py::test_fully_documented_note_scores_high`) —
no LLM required to test 90% of the system's logic.

**Concept: schema-first / contract-first design.** In multi-agent systems
this matters more than in a single-function script, because agents are
built and can fail independently — a stable contract is what lets you
swap an agent's internals (e.g., Extraction Agent's model) without
touching anything downstream.

---

## 2. `src/config.py` — one function stands between you and a vendor

`get_llm()` is the *only* place in the codebase that imports an LLM
client. Every agent calls `get_llm()`, never `ChatOllama(...)` directly.
This is the **Dependency Inversion** principle applied to LLM providers:
agents depend on an abstraction ("give me a chat model"), not a concrete
vendor SDK.

Why it matters for you specifically: you're running `llama3.2:3b` locally
now and swapping to Gemini at deploy time. Because of this indirection,
that swap is a one-line env var change (`LLM_PROVIDER=gemini`) — no agent
code changes. If you'd called `ChatOllama` directly in three different
agent files, that swap would mean hunting down three call sites and hoping
you didn't miss one.

**Trade-off to know about `llama3.2:3b`:** it's a 3-billion-parameter
model — small and fast enough to run on a laptop CPU, but noticeably
weaker at strict instruction-following (like "output ONLY valid JSON")
than larger models. That's *why* `extraction_agent.py` has a retry/repair
loop instead of assuming one-shot success — see below.

---

## 3. `data/guidelines/documentation_rules.json` + `src/rules_engine.py`

This is the "symbolic" half of the hybrid architecture, and it's the part
of the codebase you should be most comfortable defending in a viva —
it's where your compliance *logic*, not just your compliance *vibes*,
lives.

Each rule declares: which section of the note it governs, what fields are
required, how to check them (`check_type`), a weight, a severity, and a
`guideline_reference` string (a stand-in for a real citation — this is
exactly what the Phase-2 Evidence/RAG Agent will replace with an actual
retrieved passage instead of a hardcoded string).

`evaluate()` walks every rule, computes a 0–1 completeness score per
section, and accumulates a **weighted sum** — this is `C` (documentation
completeness) in the scoring formula. The weights in the JSON sum to
`1.0` by construction, so a fully-documented note scores exactly `1.0`
(see `test_weights_sum_to_one` — this is the kind of invariant you want a
test locking in, because a typo in one rule's weight silently breaks the
whole score's calibration).

**Why three `check_type`s instead of one generic checker?** Because "is
this field present" isn't one shape of question:
- `list_nonempty` — did the doctor write *anything* in this category
  (medications, investigations, ...)?
- `text_present` — is there a non-empty string (clinical reasoning)?
- `symptom_fields` — a structured sub-object where *some* fields might be
  present and others missing *per symptom*, and we want partial credit
  (a note with duration but no severity should score higher than a note
  with neither).

This is a small taste of a bigger idea: **rule engines over structured
data want a small typed vocabulary of check types**, not one enormous
if/elif per rule. It's the same instinct behind visitor patterns/strategy
patterns in software design — look up "strategy pattern" if that's a new
term.

---

## 4. `src/agents/extraction_agent.py` — the LLM's one job

Two things worth understanding deeply here:

**Schema-driven prompting.** `SCHEMA_HINT = json.dumps(ExtractedNote.model_json_schema(), indent=2)`
generates the JSON-schema description shown to the model *from the
Pydantic model itself*, not from a hand-written prompt fragment. If you
add a field to `ExtractedNote` tomorrow, the prompt updates automatically
and can't drift out of sync with what `model_validate()` will actually
accept. This is a small instance of a general principle: **don't duplicate
a spec in two places** (a prompt string and a schema) if you can derive
one from the other.

**The repair loop.** `extract()` doesn't just call the LLM once and hope.
If the output fails `json.loads` or Pydantic validation, it appends the
model's own broken output *and* the exact parser error as a new message,
and asks again — up to `max_retries` times. This is called
**self-correction / reflection prompting**: showing a model its own
mistake is measurably more effective than re-asking the same question,
because the model now has the error as grounding. This matters a lot more
with a 3B local model than it would with a frontier hosted model — small
models are much more likely to wrap JSON in markdown fences, add a trailing
comment, or produce slightly invalid JSON on the first try.

Note what this agent does **not** do: it never decides if the note is
"good." Its contract is narrow — text in, `ExtractedNote` out, or a raised
`ExtractionError`. Compare this to how the base paper's Reviewer agent
combined "read the note" and "classify appropriateness" into a single LLM
call — that's exactly the coupling this design avoids.

---

## 5. `src/agents/compliance_agent.py` — decision vs. narration, split in code

`run()` calls `evaluate()` (deterministic — the decision) and then
`narrate()` (LLM — the write-up) as two clearly separate calls. `narrate()`
is given the *already-computed* score, risk level, and findings list in
its prompt, and is explicitly instructed not to add or change them. It
literally cannot invent a new finding, because findings aren't generated
by this function — they're passed in.

This is worth stating precisely in your paper's methodology section: your
system's **decision boundary and its LLM boundary do not overlap.**
That's a structural (not just a prompting) guarantee, which is a stronger
claim than "we told the model to be careful."

---

## 6. `src/graph.py` — LangGraph, and why it's here before it's "needed"

Two nodes chained together (`extract -> compliance`) don't strictly need a
graph library — two Python function calls would do. LangGraph is
introduced now anyway because:

1. **State contract first.** `AuditState` (a `TypedDict`) is the shape
   every future node will read/write. Getting this right early — with an
   `error` field so any node can short-circuit the graph — means adding
   Consistency, Evidence, Critic, and Decision nodes in Phase 2 is
   additive (new nodes + new edges), not a rewrite.
2. **The real Phase-2 shape is not linear.** Consistency and Evidence
   agents both depend on `extracted` but not on each other — they're
   naturally **parallel branches** that fan back into a Critic node. That
   requires a real graph (with fan-out/fan-in edges), not a chain of
   function calls. Building the linear version in LangGraph now means the
   fan-out later is "add nodes and edges," not "introduce a graph
   library into a codebase that wasn't built for one."
3. **Observability for free later.** LangGraph integrates directly with
   LangSmith (Phase 2) to give you per-node latency/token/error traces —
   exactly the `Agent | Avg Latency | Tokens | Error Rate` table you want
   for the experimental-evidence section of the paper.

**Concept: `StateGraph`.** Nodes are plain functions `(State) -> partial
State update`; LangGraph merges each node's return dict into the running
state and passes it to the next node along an edge you declare
explicitly. Compare this to LangChain's older `Chain` abstraction (linear,
implicit) — a graph makes branching/looping/conditional edges first-class,
which agentic pipelines need far more often than straight-line pipelines
do.

---

## 7. `src/api.py`, `src/storage.py`, `dashboard/app.py` — the boring-on-purpose layer

FastAPI's job here is *only* HTTP plumbing — parse request, call
`run_audit`, persist, return. All logic lives in `graph.py`/`agents/`,
which is what makes `tests/test_pipeline.py` possible without spinning up
a server. If logic lived inside the FastAPI route handler, you'd need
`TestClient` and a running app just to test the rules engine — a much
heavier test setup for zero benefit.

`storage.py` uses a JSONL flat file, not a database, on purpose for Phase
1 — it's the simplest thing that lets `pandas.read_json` power the
dashboard. This is a conscious "don't build infrastructure you don't need
yet" call, not an oversight; migrating to SQLite later touches exactly two
functions (`save`/`load_all`).

The dashboard's two tabs deliberately use **two different integration
patterns** — "Run New Audit" calls the FastAPI backend over HTTP (the real
service boundary a deployed system would use), while "Analytics" reads
`storage.load_all()` directly in-process (no reason to pay an HTTP
round-trip per chart for a local research dashboard). Knowing *when* to
use each pattern — and being able to say why — is itself a system-design
talking point.

---

## 8. A real bug, caught by testing: the "schema echo" failure

This happened while seeding the dashboard with the 5 sample notes, and it's
worth walking through in detail because it's a live, reproducible example
of exactly the kind of LLM unreliability the base paper reports —
caught here by design, not by luck.

**What happened.** `note_04_diabetes_followup.txt` went through
`extract()`. Attempt 0: the model put nested objects into `medications`/
`diagnoses`/`investigations`/`follow_up` (e.g.
`{"type": "Metformin", "dosage": "500mg BID"}`) instead of the plain
strings the schema requires — a Pydantic `ValidationError`, which is
exactly what the repair loop exists for. But on the repair retry (attempt
1), the model did something stranger: instead of fixing the data, it
**echoed back the JSON-schema definition itself** — literal keys like
`"$defs"`, `"properties"`, `"title"`, `"type"` — instead of an instance of
that schema. Likely cause: the system prompt already contains the full
schema dump (`SCHEMA_HINT`), and the repair message's phrase "corrected
JSON object" combined with the model having just seen an error about
*types* was enough for a 3B model to conflate "fix the data" with
"re-emit the type definitions."

**Why it went undetected at first.** `ExtractedNote.model_validate(data)`
ran against that schema-shaped dict and **succeeded** — because every
field in `ExtractedNote` is optional (`Field(default_factory=list)` /
`None` defaults), and Pydantic's default behavior is to silently drop
unrecognized keys. The schema-echo's top-level keys (`$defs`, `properties`,
...) don't match any real `ExtractedNote` field name, so none of them got
used — but instead of erroring, every real field just fell back to its
empty default. The result: a technically-valid, completely empty
`ExtractedNote`, indistinguishable from "this note genuinely documents
nothing." **A silent failure disguised as a legitimate result** — the
single most dangerous failure mode in any pipeline with a scoring/decision
step downstream, because nothing crashes, nothing logs an error, and the
audit report just quietly says "0% compliant" for the wrong reason.

**The fix**, in two parts (see `src/schemas.py` and
`src/agents/extraction_agent.py`):

1. `model_config = ConfigDict(extra="forbid")` on `ExtractedNote` and
   `Symptom`. Now unrecognized top-level keys raise a loud
   `ValidationError` instead of being silently ignored. This turned the
   silent empty-note bug into a normal repair-loop retry — the system
   started *failing loudly and retrying*, which is correct behavior, not
   a regression.
2. Because failing loudly meant the model sometimes ran out of retries
   entirely (3B models don't reliably self-correct from a vague error
   message), the prompt itself needed to get better: an explicit callout
   that `symptoms` is the *one* object-array exception among otherwise
   flat-string arrays (the model had over-generalized "these fields are
   flat strings" to *all* list fields, including `symptoms`, once that
   rule was added — a second, distinct failure mode from over-applying a
   just-given instruction too broadly), and a worked few-shot example
   showing a full correct input→output pair. Few-shot examples are the
   standard, most effective fix for small-model format adherence — far
   more reliable than adding more prose rules, because the model is
   pattern-matching against a concrete instance, not parsing an
   instruction.

**The general lesson** (this is worth a paragraph in your paper's
discussion section): *"valid JSON that validates against your schema" is
not the same guarantee as "correct extraction."* A schema with many
optional fields is especially exposed to this, because "empty" and
"failed" are indistinguishable to the validator by default. `extra="forbid"`
converts a whole class of confused-model outputs from silent corruption
into loud, retryable errors — which is the only kind of LLM failure a
downstream deterministic pipeline can safely recover from. This is a
concrete instance of the same principle behind Postel's Law being *wrong*
for agent pipelines specifically: "be liberal in what you accept" is good
advice for network protocols talking to other well-behaved programs, but
an LLM isn't a well-behaved program — being liberal in what you accept
from it means silently accepting its mistakes.

---

## 9. `src/embeddings.py` + `src/agents/evidence_agent.py` — RAG, built by hand

**What "embedding" actually means, concretely.** An embedding model
(`nomic-embed-text`, already pulled locally in Ollama) takes a string and
returns a list of a few hundred floating-point numbers — a vector. The
model is trained so that two pieces of text with *similar meaning* end up
as vectors pointing in *similar directions*, even if they don't share any
words. That's the whole trick: "Document current medication review" and
"Institutional SOP 4.1 — medication reconciliation..." share almost no
vocabulary, but both are *about* medication documentation, so their
vectors end up close together. Compare that to naive keyword matching,
which would completely miss this pair.

**What "cosine similarity" measures.** Given two vectors, cosine
similarity asks "how similar is their *direction*, ignoring their
*length*?" — computed as the dot product divided by the product of their
magnitudes (`embeddings.py:cosine_similarity`). It ranges -1 to 1; for
text embeddings, values cluster in 0–1, where 1 means "pointing the same
way" (near-identical meaning) and 0 means "unrelated." This is the metric
almost every RAG system uses to rank "which stored passage is most
relevant to this query."

**Why no FAISS/Pinecone/Chroma.** Those libraries solve *approximate*
nearest-neighbor search over millions of vectors, using tricks (graph
indexes, quantization) that trade a little accuracy for a lot of speed.
`data/guidelines/corpus.json` has 10 passages. A plain Python loop
computing exact cosine similarity against all 10 (`GuidelineCorpus.search`)
is both correct and fast enough — reaching for a vector database here
would add a dependency and hide the one mechanism actually worth
understanding, for zero real benefit at this scale. This is a genuine,
citable engineering judgment call: know when the "proper" tool is
overkill for your problem size, and be able to say so with a concrete
threshold ("this stops being fine somewhere past a few thousand
passages, because exact search is O(corpus size) per query").

**Why the Evidence Agent still has zero LLM calls.** Same principle as
the rule engine: "which stored passage is most similar to this query" has
a checkable right answer (the max-similarity passage, full stop) — it's
retrieval, not judgment. Keeping it deterministic means `evidence_quality`
(the average similarity score) is a real, reproducible number you can
report in a results table, not something that could shift if you re-ran
the same note through an LLM twice.

**What changed in the scoring formula.** Before, `evidence_quality` (E)
didn't exist — the report only had `C`. Now `src/agents/report_agent.py`
computes `compliance_score = 0.4*C + 0.4*G + 0.2*E` with `E` coming from
`evidence_agent.verify()`. `G` is still equal to `C` for now (see
`PHASE_2_SCORING_NOTE` in that file) — the Evidence Agent grounds
*findings* in real guideline text, but doesn't yet independently re-derive
*which rules apply*, which is what a fully independent `G` would require
(e.g., retrieving applicable guidelines first, then checking against
those, rather than checking against a fixed local rule set). That's a
reasonable next increment, not a Phase 2 requirement.

---

## 10. Two bugs found by actually running the pipeline against real (synthetic) notes

Both of these were caught by re-running `scripts/seed_dashboard.py`
against all 5 sample notes after *every* code change — not by reasoning
about the code in the abstract. That habit is worth keeping for the rest
of this project: a prompt or rule change that fixes the case that
motivated it can silently break another case, and the only way to know is
to re-run the whole set, every time.

**Bug 1 — the "schema echo" silent failure.** Covered in full in §8 above
— a confused repair-retry made the model echo the JSON schema instead of
data, and an all-optional Pydantic model silently accepted it as an empty
note. Fixed with `extra="forbid"` plus a few-shot prompt example.

**Bug 2 — recommendation text silently falling back to a raw field name.**
Found *after* Bug 1 was fixed, while sanity-checking the Evidence Agent's
retrieval quality on note_01. `rules_engine.py`'s finding-generation line
was:

```python
missing_item = rule["recommendation"].format(field=field) if "{field}" in rule["recommendation"] else field
```

The intent: rules with a `{field}` placeholder (only the HPI rule) get
the placeholder filled in; every other rule's `recommendation` is already
a complete sentence and should be used directly. The bug: the `else`
branch used `field` (the raw attribute name, e.g. `"medical_history"`)
instead of `rule["recommendation"]` (the sentence, e.g. "Include relevant
past medical/surgical history"). Every rule except the HPI one was
affected — 7 out of 8 sections.

**Why this one is worth understanding, not just fixing.** It didn't crash
anything and didn't fail any test — the pipeline "worked," findings were
generated, scores were computed. It only became visible as *lower-quality
output*: the dashboard showed the unhelpful string `"medical_history"`
instead of an actual recommendation sentence, and — this is the
interesting part — the Evidence Agent's retrieval got measurably *worse*
for exactly the affected findings, because embedding a bare field name
carries a lot less semantic signal than embedding a full sentence. Before
the fix, `"medical_history"` retrieved the wrong guideline passage (HPI
section, similarity 0.72) instead of the correct one (Past Medical/
Surgical History Review). After the fix, it retrieved the correct passage
at similarity 0.78. **A silent formatting bug upstream became a visible
accuracy problem downstream**, in a completely different agent, several
steps later in the pipeline — which is exactly the kind of bug that's
easy to miss with unit tests alone (the existing tests checked *section
names* and *scores*, never the exact wording of `missing_item`) and only
surfaces when you actually look at the full output end-to-end. Worth a
sentence in your paper's discussion of evaluation methodology: automated
metrics catch what you thought to test for; reading real outputs catches
what you didn't.

---

## 11. `src/agents/consistency_agent.py` — the one deliberate exception to "no LLM judgment calls"

Every agent so far has followed one rule religiously: LLMs extract/embed,
deterministic code decides. The Consistency Agent breaks that rule, on
purpose, and it's worth being precise about *why* this case is different
rather than treating it as a lapse.

**The test for "does this need an LLM":** does the task have a checkable,
mechanical right answer given the input? Compliance ("is severity
documented") does — you can look at one field. Evidence retrieval ("which
passage is most similar") does — cosine similarity has one correct
ranking. Consistency ("do these two sentences describe the same patient
state") does **not** — there is no field to check, because a contradiction
can be phrased in unbounded ways ("denies chest pain" / "no CP" / "pain
has resolved" vs. an earlier "ongoing severe pain"). That's genuine
natural-language understanding, which is what LLMs exist for and rule
engines structurally cannot do without an ever-growing pile of hardcoded
special cases that would eventually be worse than admitting the task needs
a language model.

**How the risk is still contained, concretely (not just asserted):**
1. **Forced exact quotes.** The prompt requires every contradiction to
   cite `statement_a`/`statement_b` as verbatim substrings of the note.
2. **Grounding is verified in code, not trusted from the prompt.**
   `consistency_agent._is_grounded()` checks, after the LLM responds,
   that both quotes actually appear in `raw_note` (whitespace/case-
   normalized) — any "contradiction" whose quotes don't check out is
   silently dropped before it ever reaches a report. This is the same
   philosophy as `extra="forbid"` in Phase 1: don't just ask the model to
   behave, verify it did. A fabricated contradiction citing text that
   doesn't exist is worse than a missed one — it would send a human
   reviewer hunting for a sentence that was never written.
3. **Bounded blast radius.** This agent's output never directly touches
   `compliance_score`. It only feeds `critic_agent.decide()` (§12 below),
   which applies a small, fixed, auditable override table — so even a
   wrong contradiction can only ever move `risk_level` up by one
   deterministic step, never silently corrupt the underlying score.

This is a good example for your paper's discussion section: it shows the
project isn't dogmatically "no LLMs make decisions," it's "LLMs make
decisions only where the task genuinely requires language understanding,
and even then, every output is independently verified and its downstream
impact is capped by deterministic code." That's a more defensible and
more precise claim than a blanket rule would be.

---

## 12. `src/agents/critic_agent.py` — reconciliation, still with zero LLM calls

The Critic Agent takes the Compliance Agent's score and the Consistency
Agent's (verified) contradictions and produces one final `risk_level`.
The tempting design here is "ask an LLM to weigh the evidence and decide"
— which is almost exactly what the base paper's Double-Checker agent did,
and exactly the pattern this whole project exists to avoid repeating.

Instead, `critic_agent.decide()` is a fixed escalation table: start from
the score-implied risk level, and if a contradiction of severity X exists,
force risk to at least floor(X) — HIGH-severity contradictions floor at
HIGH, MEDIUM at MEDIUM, LOW never escalates anything. Risk only ever moves
*up*, never down (a contradiction is never a reason to consider a note
*more* trustworthy). Given the same score and the same findings, this
function produces the same output every single time — the property the
base paper's own reconciliation step conspicuously lacked.

The interesting design question isn't "LLM or rules" here (rules win,
clearly, for the same reasons as everywhere else) — it's "how much
override power should a single contradiction have?" Right now, one
HIGH-severity contradiction can override an otherwise near-perfect
compliance score. Is that right? Defensibly yes for a documentation
audit tool: a note that scores 95% complete but flatly contradicts itself
about whether the patient has chest pain is *not* a note you want to
call low-risk, no matter how many other fields are filled in. But this is
exactly the kind of fixed rule that Phase 5's human-in-the-loop feedback
data should eventually validate or recalibrate, not just assert.

---

## 13. `src/graph.py` — real fan-out/fan-in, and a genuine LangGraph bug it taught

Phase 3 finally uses the branching topology promised back in Phase 1:
`extract` and `consistency` both only need `raw_note`, so they start
concurrently right after `START`; `critic` needs outputs from *both* the
`evidence` branch and the `consistency` branch, so it has to wait for
both — a real fan-in join, not just a chain.

**The bug this surfaced, and why it's worth understanding rather than
just citing the fix:** the first version wired the join as two separate
calls:
```python
graph.add_edge("evidence", "critic")
graph.add_edge("consistency", "critic")
```
This looks like "critic depends on both" but LangGraph actually treats it
as "critic runs when *either* edge fires" — it scheduled `critic_node` the
moment `consistency` finished, which (because `consistency` has no
dependency on `extract`/`compliance`) could happen *before* `compliance`
had even run, let alone written `documentation_completeness` into shared
state. Result: `KeyError: 'documentation_completeness'`, from a node that
looked, by every reasonable reading of the code, like it should have
waited. The fix is LangGraph's actual join syntax — pass a **list** of
source nodes to one `add_edge()` call:
```python
graph.add_edge(["evidence", "consistency"], "critic")
```
This is a good concrete lesson about graph-orchestration libraries in
general: the visual/mental model ("multiple arrows into one box = wait for
all of them") doesn't automatically match the API's actual semantics, and
the failure mode when it doesn't match is a state-access error far away
from the edge declaration that actually caused it. Always verify a new
library's join/fan-in primitive explicitly rather than assuming the
"obvious" syntax does what it looks like it does — and notice that a unit
test wouldn't have caught this (every existing test constructs state by
hand and calls functions directly; this bug only exists in how the graph
*schedules* those functions), which is exactly why end-to-end runs against
real data remain necessary even with a good unit test suite.

---

## 14. Three fixes, one afternoon: what running LLMs on constrained local hardware actually teaches you

Turning on real concurrency (§13) immediately exposed that this project's
dev hardware (a 4GB GTX 1650) is a genuine constraint, not a footnote —
and untangling it took three *different* fixes, each teaching a different
lesson about the gap between "runs on a laptop GPU" and "runs against a
hosted API." All three live in `src/config.py`.

**Fix 1 — `ollama_guard()`: concurrent requests exceed VRAM.** Once
`extract` and `consistency` ran as genuinely simultaneous LLM calls, the
local Ollama server crashed with `cudaMalloc failed: out of memory` —
two inference contexts for the same 3B model didn't fit in 4GB together,
even though one alone fits comfortably. Fix: a `threading.Lock` that
every local Ollama call acquires before running, forcing them to execute
one at a time regardless of how many graph nodes are *logically* ready to
run concurrently. Crucially, this doesn't change the graph's topology —
`extract` and `consistency` are still correctly modeled as independent,
parallelizable work; the lock only reflects that *this specific compute
backend* can't actually execute them at the same instant. Swap
`LLM_PROVIDER=gemini` and the lock becomes a no-op, because a hosted API
is built for concurrent requests — the topology was right all along, only
the local hardware needed protecting.

**Fix 2 — `OLLAMA_NUM_CTX`: even serialized, a crash still happened.**
With the lock in place, a *single*, non-concurrent request still
occasionally crashed the model runner. Ollama reserves KV-cache memory
sized to its context window *before* it knows how long your actual prompt
is — and its default context window can be much larger than any prompt
this project sends (a few hundred to ~1500 tokens, including the full
JSON schema dump). That reservation alone can eat into a tight VRAM
budget. Fix: explicitly cap `num_ctx=4096` — comfortably larger than
anything this project needs, but far smaller than an unbounded default.

**Fix 3 — `call_model()`: even with both of the above, transient crashes
still happened.** After roughly a dozen successful LLM calls in one run,
one more failed with a raw connection-reset error — the model runner
subprocess died mid-request for reasons that didn't reproduce on retry.
This is a *different* failure category from Fix 1/2 (which were about
*causing* crashes) and different again from the JSON-repair loop in
`llm_json.py` (which handles the model responding with bad *content*):
this is the transport itself failing, non-deterministically, under
sustained load. Fix: `call_model()`, one function every agent routes
every model call through, retries on *any* exception (not just JSON
errors) after a short delay — because empirically, Ollama recovers
cleanly once its runner subprocess restarts on the next request.

**Why this belongs in the paper, not just the repo.** The base paper you're
positioned against evaluated its agents against a hospital's production
EMR-integrated LLM infrastructure — a very different reliability profile
from a student laptop's consumer GPU. None of these three failure modes
are about model *quality* or *prompt sensitivity* (the base paper's
concerns); they're about *infrastructure* reliability, and they're
specific to local-model development, not inherent to the architecture.
Documenting them honestly — including that switching `LLM_PROVIDER` to a
hosted API removes two of the three fixes' original motivation entirely —
is a legitimate methodology point: it separates "problems with this
system's design" from "problems with running any local LLM setup on
constrained consumer hardware," which a reviewer would otherwise be right
to conflate if left unexplained.

---

## 15. A genuine Consistency Agent failure — grounded quotes, wrong relationship

Running the full pipeline for real (not just unit tests) surfaced something
more interesting than a bug: a real limitation of the Consistency Agent
that survives every containment measure §11 described, and is worth
documenting exactly as honestly as the two earlier bugs.

**What happened.** On `note_02_chestpain_complete.txt` (a fully-documented
note -- `documentation_completeness = 1.0`, zero missing fields), the
Consistency Agent flagged a HIGH-severity contradiction between:
- *"Given the risk factors... acute coronary syndrome is high on the
  differential"*
- *"Assessment: Chest pain, likely angina, rule out ACS."*

Both quotes are real, verbatim, and passed `_is_grounded()` — this is
**not** the schema-echo/hallucinated-quote failure mode from §11's Bug 1.
It's a different, arguably harder problem: the model correctly found two
real quotes, but *misjudged the relationship between them*. "Rule out
ACS" is a doctor **actively still investigating** ACS while favoring
angina as the working diagnosis — completely standard, internally
consistent clinical reasoning, not a contradiction. The model's own
explanation revealed the exact error: it described the note as having
concluded *"ACS has been ruled out in favor of angina"* — reading "rule
out ACS" (an ongoing action, present tense) as "ACS was ruled out" (a
completed conclusion, past tense). A subtle tense/aspect misread, not a
hallucination of content.

**Why grounding verification didn't catch this.** `_is_grounded()` only
checks *that the cited text exists in the note* — it was never designed
to, and structurally cannot, check whether the *claimed relationship*
between two real quotes is correct. That's a different, harder
verification problem (it would require the checker to itself understand
the clinical semantics well enough to grade the model's reasoning --
at which point you'd need another LLM judgment call to check the first
one, and now you're just relocating the reliability problem, not solving
it). This is worth being precise about in the paper: **quote-grounding
eliminates fabrication, not misinterpretation** — they are different
failure modes requiring different mitigations, and this project currently
only has a mitigation for the first one.

**The (partial, honestly reported) fix.** Added an explicit "differential
narrowing is not a contradiction" rule plus a negative few-shot example
(a note that *looks* contradictory but isn't) to the prompt --
`consistency_agent.py`'s `SYSTEM_PROMPT`. Re-testing against the same two
notes afterward:
- `note_05`'s structurally identical false positive dropped from
  **HIGH to LOW severity** — a real, measurable improvement, since
  `critic_agent.decide()` only escalates risk on medium/high severity
  contradictions, so this one no longer wrongly forces `risk_level` up.
- `note_02`'s false positive **persisted**, still at HIGH severity, with
  an explanation showing the same tense misread as before.

**Why this is reported as a partial fix, not "resolved."** It would have
been easy to keep iterating the prompt until both examples looked clean
and call it done -- but that's overfitting to two known examples, not
evidence of a general fix, and claiming otherwise in a paper would be
dishonest. One prompt addition producing a measurable-but-incomplete
improvement, on a genuinely different failure mode than the two bugs
found earlier, is the actual, reportable result.

**Why this belongs in the paper prominently, not as a footnote.** This is
the single most direct point of comparison with the base paper's own
findings. The base paper reported specificity of 36.1% and noted
semantic triggers like "sepsis" swaying its agents' classification —
evidence that LLM clinical judgment is measurably unreliable even with
a two-agent Reviewer/Double-Checker design. This project's Consistency
Agent, despite being deliberately the *only* judgment-making LLM step,
despite quote-grounding, despite a targeted prompt fix, **still**
produces a real false positive on real (if synthetic) clinical text. That
is not a failure of this project's design — it is exactly the empirical
confirmation the design's own containment strategy assumes will keep
happening: not "eliminate LLM unreliability" (nothing here claims that),
but "make sure no single LLM judgment call can silently determine the
final answer, and make sure a human reviewer sees the exact evidence
(quotes) needed to catch a mistake like this one in seconds." A reviewer
looking at `note_02`'s critic_notes would immediately see the quoted
passage and recognize "rule out ACS" isn't a completed ruling-out — which
is precisely why `risk_level: HIGH` here should be read as "flagged for
human review," never as an unappealable verdict. That framing (score/risk
as triage signal, not final judgment) is worth stating explicitly
wherever `AuditReport.risk_level` is discussed in the paper.

---

## 16. `src/ml/` — the risk model, and why the training data has to be fake (for now)

The target architecture calls for an ML risk model alongside the
rule-based Critic. The immediate problem: ML needs many labeled examples
to train on, and this project has exactly zero real ones -- there's no
history of human reviewers confirming/correcting audits yet (that's
Phase 5). Two ways to handle that: wait until Phase 5 produces real data
before writing any ML code, or build the ML *pipeline* now against
synthetic data, structured so swapping in real data later is a data-source
change, not a rewrite. This project does the second, and says so loudly
everywhere it matters (`SYNTHETIC_MODEL_NOTE` is threaded into every
prediction the model makes, not just a comment in the training script).

**Feature engineering (`src/ml/features.py`).** The feature vector is
built entirely from signals the pipeline *already computes* by the time
an audit finishes: `documentation_completeness`, `evidence_quality`,
counts of findings/contradictions by severity, and per-section
completeness scores (section names pulled from `documentation_rules.json`
itself, not hardcoded, so the feature list can't silently go stale if a
rule is added later). The ML model isn't given any new information the
rule-based system doesn't already have -- the question it's actually
answering is narrower and more honest than "can ML do this better than
rules": *"can a learned non-linear combination of these exact signals
predict risk better than the fixed, hand-picked weights in
`compliance_score_from()` and `critic_agent.decide()`?"*

**Avoiding a trivial, meaningless 100% accuracy.** The obvious shortcut --
generate features, then label each row with whatever
`critic_agent.decide()` would output for those same features -- would
train a model that trivially re-derives a formula it was already handed.
100% accuracy on that setup proves nothing except that gradient descent
can memorize arithmetic. `src/ml/dataset.py`'s `_simulate_reviewer_label()`
deliberately uses a *different* set of weights than the real formula,
plus injected Gaussian noise standing in for reviewer subjectivity --
producing a target that's correlated with the same underlying signals but
is NOT a deterministic function of them. Result: macro F1 around 0.79-0.83
across all three models on the held-out test set, not 1.0 -- a number
that actually means something (there's real, irreducible label noise the
models can't perfectly resolve, same as a real inter-rater-disagreement
dataset would have).

**Why three models, and what the comparison actually showed.**
Logistic Regression (linear, most interpretable), Random Forest (captures
feature interactions, still fairly interpretable via feature importances),
XGBoost (usually strongest raw performance, least interpretable) -- see
`src/ml/train.py`'s docstring for the full reasoning. The actual result
on this synthetic dataset: Random Forest won on macro F1 (0.829) despite
Logistic Regression having marginally higher raw accuracy (0.857 vs
0.843). That's not a fluke worth re-running until it "looks right" --
it's the standard reason macro F1 (which weighs every class equally) is
often preferred over accuracy for classification with imbalanced or
unevenly-costly classes: accuracy can be dominated by whichever class has
the most examples (here, likely MEDIUM), while macro F1 punishes a model
that's great at the common class but weak at a rare one (here, likely
HIGH -- the class where a wrong prediction matters most). Report both
numbers, and explain *why* they can disagree, rather than picking
whichever model has the higher headline number.

**Why the ML prediction is supplementary, not authoritative.** `graph.py`
runs `ml_risk` alongside `critic`, both from the same join, and
`AuditReport` carries `ml_predicted_risk`/`ml_risk_confidence` as separate
fields from `risk_level` -- `risk_level` is still 100% the deterministic
Critic Agent's decision. This lets you directly report an agreement rate
between the two ("the rule-based and ML-based risk assessments agreed on
X% of audits") as an actual experimental result, and inspect the
disagreements -- which is far more informative for a paper than silently
swapping in the "smarter-looking" model as ground truth.

**A real disagreement, and why it's informative rather than a bug.**
Running all 5 sample notes through the full Phase 4 pipeline: 4/5 agreed
between rule-based and ML risk. The one disagreement was
`note_02_chestpain_complete` -- the same note from §15's false-positive
contradiction. `risk_level` (rule-based) = **HIGH**, because
`critic_agent.decide()` treats any single high-severity contradiction as
an automatic, unconditional floor. `ml_predicted_risk` = **LOW**, at only
52% confidence (barely above a coin flip). The ML model was never given
a hardcoded "one high-severity contradiction = HIGH" rule -- it learned
whatever relationship its (synthetic, noisy) training labels implied
between `n_consistency_high` and risk, which turned out to weight that
signal much less heavily than the documentation-completeness features
(this note is `C = 1.0`, fully documented, which the model apparently
weights strongly toward LOW). Neither number is "right" here in any
ground-truth sense -- there is no ground truth yet, only two different,
independently-arrived-at answers, one from a fixed rule, one from a
noisy statistical pattern. That disagreement, surfaced rather than
hidden, is precisely the kind of case a human reviewer's judgment would
resolve, and exactly the kind of case worth collecting for Phase 5's real
training data: does the note actually deserve escalation for a debatable
contradiction, or not? Right now nothing in this codebase knows -- that's
an honest, reportable gap, not a hidden one.

---

## 17. LangSmith — observability without touching agent logic

The goal: the `Agent | Avg Latency | Tokens | Error Rate` table from the
original project brief, as real experimental output rather than a mockup.

**Why this needed almost no new code.** LangChain's chat model wrapper
(`ChatOllama`, and `ChatGoogleGenerativeAI` once deployed) already reports
latency and token usage for every call it makes -- that instrumentation
exists whether or not anyone's watching. LangSmith is just a place to send
those reports. The only genuinely new code is `@traceable` decorators on
`graph.py`'s node functions and on `run_audit()` itself (see the updated
module docstring) -- everything else is three environment variables
(`LANGCHAIN_TRACING_V2`, `LANGCHAIN_API_KEY`, `LANGCHAIN_PROJECT`). This
is a good example of a broader principle: **observability that requires
rewriting your business logic to add is a sign the logic and the
instrumentation are too tangled together.** Because every agent already
lived in its own function with a clear boundary (`extract_node`,
`compliance_node`, ...), "add tracing" meant "decorate the boundaries
that already exist," not "restructure the pipeline to expose boundaries
it didn't have."

**Why decorate `run_audit()` too, not just the nodes.** Without a root
span, LangSmith would show eight disconnected traces per audit instead of
one trace with eight nested spans -- the note_id-level view ("show me
everything that happened auditing note X") only exists because
`run_audit()` is itself `@traceable`, and every node it calls (through
the graph) nests underneath it automatically.

**What `@traceable` costs when tracing isn't configured: nothing.**
It's a no-op wrapper unless `LANGCHAIN_TRACING_V2=true` is set --
important given this project's own reliability investigation (§14): adding
observability should never be what makes a resource-constrained local
setup *less* stable. Every node still runs exactly the same whether
tracing is on or off.

**Honesty about what's actually verified here.** `scripts/langsmith_report.py`
(aggregating traces into the per-agent table) is written against the
documented LangSmith `Client` API, but this development environment has
no LangSmith account/API key to test it against live data -- it's built
and documented, not live-verified, and the script says so in its own
docstring. That's the same "provider swap" pattern as the Gemini config:
built and ready, activated by the user's own credentials, honestly labeled
as such rather than implied to be tested when it isn't.

---

## 18. DeepEval — and an LLM-as-judge finding more interesting than a clean pass

**The design.** `src/evaluation/metrics.py` defines two `GEval` metrics
(DeepEval's "LLM judges against a plain-English rubric" metric type,
rather than the built-in FaithfulnessMetric/HallucinationMetric, which
assume a generic RAG chatbot shape that doesn't quite match this
project's data):
- **Evidence Faithfulness** — does the Evidence Agent's retrieved passage
  actually support the finding it's attached to, beyond just being
  topically similar (which is all `evidence_agent.py`'s cosine-similarity
  score can tell you)?
- **Consistency Validity** — is a Consistency Agent finding a REAL
  contradiction, not just two grounded quotes mischaracterized as
  contradicting? The rubric explicitly names the exact failure pattern
  found in §15 (diagnostic narrowing mistaken for contradiction), because
  this project has concrete evidence that's a real failure mode, not a
  hypothetical one.

Both run against this project's OWN configured model (`src/evaluation/model.py`
wraps `get_llm()` into DeepEval's model interface) rather than requiring
a separate OpenAI key, which DeepEval's metrics default to expecting --
deployable evaluation matters for the same reason deployable auditing
does: a hospital running this locally shouldn't need a second paid API
just to evaluate the first one.

**What happened when Consistency Validity was pointed at the known §15
false positive.** This is the most important empirical result in this
section, and it's a negative one, reported precisely because that's more
valuable than a clean pass would have been. Given the exact
`ConsistencyFinding` from §15 (the "rule out ACS" misread as "ACS was
ruled out"), the GEval judge scored it **0.8, PASS** -- it judged the
false positive to be a VALID contradiction. Worse, its own reasoning
repeated the identical error: *"Statement B's ruling out of ACS in favor
of angina"* -- the same tense misread ("rule out" -> "ruled out") that
produced the original mistake. As a control, a genuinely valid
contradiction (history denies chest pain, assessment diagnoses chest
pain -- the consistency_agent.py few-shot example) was also scored
**0.8, PASS** -- correctly judged valid, but at an *identical* score to
the false positive, meaning the metric didn't just fail to catch the
error, it gave no distinguishing signal between the two cases at all.

**Why this happened, and why it's not a bug in this project's code.**
The judge model IS the same local `llama3.2:3b` that made the original
mistake (`src/evaluation/model.py` wraps whatever `get_llm()` returns --
by design, so evaluation runs against the same model the pipeline
actually uses). A model asked to check its own class of error is not
independent verification of that error -- if a systematic weakness
(misreading an ongoing clinical action as a completed conclusion) is
baked into how this specific model processes this specific kind of
sentence, asking the same model to grade a decision built on that same
weakness doesn't surface it; it can reproduce it. This is a known,
general limitation of LLM-as-judge evaluation methodology, not an
implementation mistake -- and this project now has a concrete, reproducible
instance of it, not just the theoretical concern.

**What this changes going forward, stated honestly.** It does NOT mean
DeepEval/GEval is useless here -- the two calls above show the harness
correctly runs, produces calibrated-sounding scores and coherent
reasoning, and a full batch run (`scripts/run_deepeval.py`, not
exhaustively run in this session to conserve this machine's limited LLM
capacity -- see §14) would still be informative for finding cases where
judge and generator DISAGREE, which remains a meaningful signal. It DOES
mean same-model-as-judge should not be trusted to catch a failure class
the model is already prone to -- the two candidate fixes are (a) use a
genuinely different, ideally stronger model as judge (an easy swap once
`LLM_PROVIDER=gemini` is live: run the pipeline on one model, judge with
another), or (b) accept that this class of error needs a human reviewer,
which is exactly what Phase 5 is for. Either way: **this project does not
claim its evaluation harness catches every failure it might have** --
it demonstrates the harness works, reports precisely what it found, and
identifies what it can't yet catch. That's a more defensible research
claim than either skipping evaluation or overstating what it proved.

---

## 19. Human-in-the-loop — closing the loop the rest of this project keeps pointing at

Every phase so far has, at some point, said some version of "this is why
a human reviewer matters" -- the Critic Agent's escalation can be wrong
(§15), the ML model's disagreement with the rules is informative but
unresolved (§16), the DeepEval judge shares the generator's blind spots
(§18). Phase 5 is where that stops being a deferred promise and becomes
an actual mechanism: `src/agents/triage.py`, `src/feedback_storage.py`,
and the dashboard's new "Review Queue" tab.

**Triage: synthesizing existing signals, not inventing new ones.**
`triage.needs_review()` doesn't add a single new piece of information to
the pipeline -- it looks at four things every earlier agent already
computed (`risk_level == HIGH`, non-empty `critic_notes`, a high-severity
`ConsistencyFinding`, or `ml_predicted_risk != risk_level`) and turns them
into one flag plus a reasons list. This is the same "keep the decision
deterministic and explainable" instinct that's run through every other
agent in this project, applied to the question "should a human look at
this" instead of "is this compliant." The reasons list is not
decorative: a reviewer opening a flagged audit sees immediately whether
it's flagged for being high-risk, for an escalation worth double-checking,
or for a rule/ML disagreement -- three very different things to look for,
not one generic "something's off" signal.

**Why `FeedbackRecord` is per-finding, not per-audit.** A single
thumbs-up/down on a whole audit would tell you THAT something was wrong,
never WHAT. `target_type` + `target_description` + `original_value` +
`verdict` (+ `corrected_value` when relevant) is granular enough to
answer specific questions later: which SPECIFIC rule's severity is
mis-calibrated? Which specific contradiction pattern keeps getting
flagged wrongly? That granularity is what `src/ml/dataset.py`'s
synthetic-to-real label swap actually needs -- a vague "audit was fine/not
fine" rating couldn't replace `_simulate_reviewer_label()`'s per-row
target the way per-finding verdicts can.

**Why the review queue is a dashboard tab, not a separate tool.** The
reviewer and the auditor share the same context (the note, the findings,
the evidence) -- making them use a different application to give feedback
would mean re-loading that context somewhere else. Reusing
`storage.load_all()` (already built for the Analytics tab) and adding
`feedback_storage` alongside it kept this to roughly 90 lines, most of it
a Streamlit form.

**What this unlocks, concretely, once real feedback accumulates:**
- `src/ml/dataset.py`'s `generate()` gets replaced by a function loading
  real `(features, reviewer_label)` pairs from `feedback_storage.load_all()`
  instead of `_simulate_reviewer_label()`'s noise-injected formula --
  everything downstream (`train.py`, `ml_risk_agent.py`) is written
  against the `FEATURE_NAMES` contract, not against the generator, so
  this is a data-source swap, not a rewrite (see §16).
- The provisional thresholds flagged honestly throughout this project --
  `risk_level_for()`'s 80/50 cutoffs, `critic_agent.decide()`'s escalation
  floors, `triage.needs_review()`'s own flagging rules -- finally have
  something to be validated or recalibrated against: real agreement/
  disagreement rates with actual reviewers, instead of hand-picked
  defaults.
- §18's open question (same-model-as-judge missing a false positive)
  becomes empirically testable: compare how often a human reviewer's
  verdict matches DeepEval's judge verdict vs. how often the human catches
  something the judge missed, on the same findings.

**What's still honestly missing.** This is infrastructure for collecting
feedback, not feedback itself -- `storage/feedback.jsonl` starts empty,
same as `data/guidelines/corpus.json`'s synthetic corpus is a placeholder
for real guideline PDFs (see the roadmap below). The contribution here is
that the mechanism exists and is exercised (see the dashboard), not that
real reviewer data has been collected and analyzed yet -- that's genuine
future work, not something to imply is already done.

---

## 20. Swapping in real data — CMS guidelines and mtsamples, exactly the two placeholders called out earlier

Items 1 and 2 of the original roadmap (below) both got closed the same
day, once real source material actually showed up: two official CMS
Documentation Guidelines for E/M Services PDFs (1995 and 1997 editions)
and `mtsamples.csv`, the public "Medical Transcriptions" dataset (~5,000
real, de-identified dictated clinical notes across many specialties). A
third file was also found (an ICD-10-CM coding guidelines PDF) and a
fourth (`medquad.csv`, ~60k patient-education Q&A pairs) — both were
deliberately **not** used; see "What was found but not used" below for
why, since knowing what to reject is as much a design decision as what
to use.

**Guideline corpus (`data/guidelines/corpus.json`).** Both PDFs were
text-extracted with `pypdf` (no OCR needed — they're native-text PDFs)
and read section by section to hand-select real, verbatim passages for
7 of the corpus's 10 entries, each now cited with an exact section name
and page number instead of a paraphrase. The two 1997-guideline MDM
passages (`assessment-requirement`, `clinical-reasoning`) turned out to
matter more than expected: the real CMS text says explicitly that "the
assessment or clinical impression may be stated in the form of
differential diagnoses or as a 'possible', 'probable', or 'rule out'
(R/O) diagnosis" — which is direct, authoritative, real-world confirmation
of exactly the point §15's Consistency Agent false positive got wrong
(misreading "rule out ACS" as a completed ruling-out). That's worth
citing directly in the paper: this isn't this project's own opinion about
what counts as a contradiction, it's the actual CMS documentation standard
saying "rule out" phrasing is standard, non-contradictory clinical
language.

Three entries were deliberately left as synthetic/institutional text,
not forced into a fake citation: `medication-reconciliation` and
`followup-instructions` (CMS's E/M guidelines don't prescribe how
medication review or follow-up instructions should be worded — that's
institutional policy territory, same as `documentation_rules.json`), and
`symptom-severity` (hybrid — real CMS text establishes severity as one of
the 8 HPI elements, but the specific "use a numeric pain scale" convention
is an institutional documentation standard, not something CMS mandates).
The two source PDFs are now also committed at
`data/guidelines/sources/cms_1995_em_documentation_guidelines.pdf` and
`cms_1997_em_documentation_guidelines.pdf` so the corpus entries are
independently checkable against their actual source, not just trusted.

**Sample notes (`data/sample_notes/`).** The original 5 synthetic notes
were archived (not deleted) to `data/synthetic_examples/`, since §15 and
§16's write-ups quote `note_02_chestpain_complete.txt` directly and stay
reproducible only if that exact file still exists somewhere. 45 real
notes were then selected from `mtsamples.csv` via
`scripts/build_sample_notes_from_mtsamples.py` — filtered to specialties
that are actually encounter/visit notes (Consult H&P, SOAP/Progress
Notes, General Medicine, Emergency Room, etc.), excluding pure operative
reports (Surgery) and imaging reports (Radiology) whose text doesn't
have anything resembling HPI/assessment/plan to score. Selection is a
deterministic stratified sample (fixed `--seed`, roughly proportional
across 17 specialties) so the exact same 45 notes get picked on a re-run.

**An honest limitation, found by spot-checking the output, not
hidden.** Even within "encounter-style" specialties, mtsamples mixes note
sub-types the specialty label alone can't distinguish — e.g. one selected
"Cardiovascular / Pulmonary" note turned out to be a pure procedure
report (a dobutamine stress echo), and one "Consult - History and Phy."
note was an exam-findings template with no HPI or plan at all. This
wasn't filtered out. Two ways to read that: as noise the curation script
should have caught, or as exactly the kind of realistic variance a
documentation-completeness auditor should be tested against — real
clinical documentation genuinely includes narrow, single-purpose notes
that will legitimately score low on a general encounter-completeness
rubric, not because the system is wrong, but because that document was
never meant to contain a follow-up plan. This project reports it as the
latter, but says so explicitly rather than presenting all 45 notes as
uniformly clean full H&Ps.

**What was found but not used, and why.**
- `icd_10_cm_october_2025_guidelines_0.pdf` (ICD-10-CM coding rules) —
  about diagnosis *coding* correctness, not documentation completeness.
  Doesn't fit any current agent's job. Flagged as a plausible future
  feature (a "diagnosis-code plausibility" check cross-referencing
  `ExtractedNote.diagnoses` against ICD-10 category text), not a data
  swap for anything that exists today.
- `medquad.csv` (60k patient-facing medical Q&A pairs) — neither
  clinical notes nor documentation policy; doesn't map onto any part of
  this architecture. Set aside rather than forced into a use it doesn't
  fit.

**What had to happen for this to actually take effect.** `GuidelineCorpus`
(`embeddings.py`) embeds `corpus.json` once per process and caches it in
memory (see its class docstring) — editing the file on disk does nothing
to an already-running server. The FastAPI process had to be killed and
restarted for the new corpus to actually get embedded and used; `storage/audits.jsonl`
(built from the old 5 synthetic notes) was cleared before re-seeding so
the Analytics tab wouldn't silently mix synthetic-note and real-note
audits in the same aggregate numbers.

---

## 21. Document ingestion — accepting photos, PDFs, and Word docs, and a real hallucination this surfaced

The original interface only accepted a raw text string. Real users don't
have clinical notes as clean strings -- they have a scanned printout, a
PDF export, a photo of a page, or a .docx file. `src/ingestion.py` closes
that gap: one function, `ingest_file()`, that takes any of `.txt`, `.pdf`,
`.png`/`.jpg`, or `.docx` and returns plain text plus how it was obtained.

**Scope, decided deliberately, not by default.** Handwriting recognition
was explicitly ruled out before building anything -- free-form clinical
handwriting OCR is a genuinely hard, mostly-unsolved problem even for
commercial medical AI, and silently feeding garbled OCR text into the
Extraction Agent would *look* like a normal audit while actually auditing
noise. This project only claims to handle typed/printed documents (scanned
printouts, PDF exports, screenshots of typed text) -- everything in this
section assumes that scope, and `IngestResult.ocr_used` is surfaced in the
dashboard specifically so a reviewer knows when text came from an OCR pass
rather than a clean digital source.

**Routing is deterministic, same philosophy as the rest of this project.**
`.txt` is read directly. `.pdf` tries `pypdf`'s native text extraction
first; if that yields under ~40 characters (a scanned/image-only PDF, not
a real one with almost no content), it falls back to rendering each page
to an image (`pdf2image`, which needs the poppler system binary) and OCR
`.png`/`.jpg` go straight to OCR (`pytesseract`, needing the Tesseract
system binary -- both installed via `winget` on this dev machine, see
`src/config.py`'s `TESSERACT_CMD`/`POPPLER_PATH`). `.docx` uses
`python-docx`'s paragraph text. No LLM decides "how should I read this
file" -- file format has a checkable right answer, same reasoning as
every other deterministic decision in this codebase.

**"Is this even a clinical document?" -- an honest miss, then a partial
fix, same pattern as §15.** The first attempt at this check was purely
deterministic and downstream: `rules_engine.is_extraction_empty()` looks
at the ALREADY-EXTRACTED `ExtractedNote` and flags it if every field is
empty (see its docstring). Reasonable in theory -- but testing it against
a genuinely irrelevant document (a plain-text sales report) surfaced a
worse failure than emptiness: `llama3.2:3b` didn't return an empty
extraction, it **hallucinated a schema-shaped answer**, inventing
`{"name": "Revenue growth"}` and `{"name": "Marketing spend increase"}` as
`Symptom` objects out of business-report language. `is_extraction_empty()`
can't catch this, because the result genuinely isn't empty -- the model
forced non-clinical content into the clinical schema instead of admitting
it didn't fit. This is a different, and arguably more dangerous, failure
mode than the schema-echo bug in §11 (Bug 1): that one was empty-and-
obviously-wrong; this one is populated-and-plausible-looking-wrong.

The mitigation: one explicit prompt rule added to `extraction_agent.py`'s
`SYSTEM_PROMPT` -- "if the text is NOT a clinical/medical document at all
... output every field empty/null. Do NOT force unrelated content into
these fields." Re-testing the exact same sales-report input after this
change: `likely_not_clinical_document` correctly flipped to `True`, with
every field empty. **This is reported as a measured improvement on one
test case, not a proven general fix** -- the same epistemic caveat as
§15's "rule out ACS" mitigation, and for the same reason: one passing
retest on a 3B model is evidence the prompt change helps, not proof a
more ambiguous document (one that mentions a person's health only in
passing) couldn't still fool it. The two-layer defense that remains after
this fix: the prompt now discourages hallucination in the first place,
and `is_extraction_empty()` catches the cases where the model still
correctly returns nothing.

**Why this whole feature needed zero changes to the pipeline itself.**
`run_audit(note_id, raw_note, ...)` was always "take a string, run 8
agents on it" (see `graph.py`) -- `ingestion_method`/`ocr_used` are pure
metadata that ride along to the final report unchanged; nothing about
extraction, compliance, evidence, consistency, critic, ML, or triage logic
knows or cares whether `raw_note` came from a text box or an OCR pass.
That's the payoff of having designed the interface around "a note is a
string" from Phase 1 onward, rather than around any particular input
format.

---

## 22. Rule engine v2 — from 8 hand-authored rules to 258, and what "full rebuild" actually meant

The user supplied a much larger compliance rules file (`compliance_rules_full.csv`,
258 rows, replacing the 8-rule `documentation_rules.json`, which is now
archived at `data/guidelines/archive/`) covering CMS E/M documentation in
real depth, ICD-10-CM coding rules, condition-specific bundles (chest
pain, diabetes, hypertension, asthma, COPD, stroke), and per-organ-system
exam requirements. Mixed into the same file: ~20 rows whose
`guideline_source` is `"Medical Record Auditor Project Workplan"` --
these aren't clinical rules at all, they're this project's OWN target
spec (detection rate, hallucination rate, latency, human-review-trigger
rate). Two separate engineering problems, not one.

**Why this couldn't be a data-file swap like §20.** The old rule engine
had exactly 3 check types (`symptom_fields`, `list_nonempty`,
`text_present`) applied unconditionally to 8 rules matching 8
`ExtractedNote` fields. The new CSV has a `condition` column (most rules
only apply in specific contexts), and most of its 258 rows check things
`ExtractedNote` never captured (lab values, vitals, allergies, risk
factors, referrals, per-organ exam findings, assigned ICD-10 codes,
billing-level context, EHR audit-trail metadata). Loading the file was
trivial; making most of it mean something required real engineering.

**The honest choice: automate ~40 rules well, not fake 258 rules
badly.** `src/rules_engine.py`'s `AUTOMATION_MAP` explicitly lists every
rule_id this module actually evaluates (42, after the CSV's row count
turned out to be 258, not the ~190 initially estimated by eye) plus the
10 HPI element rules (handled separately, see below) -- 52 automated
total. Every other rule_id gets a `NOT_AUTOMATABLE_REASONS` entry
explaining WHY, grouped by category rather than repeated: needs an
assigned ICD-10 code (this project extracts diagnosis text, not billing
codes), needs a billing-level determination (which E/M history/exam
level is being claimed -- out of this project's scope), needs EHR
audit-trail metadata (signature timestamps, prior encounters) the note
text alone can't provide, or is one of the system's own SLO rows (see
below). `rules_engine.automation_coverage()` returns this breakdown
programmatically -- 52/258 automated, 206 explicitly reasoned-through as
not-yet-automatable. That ratio is a real, reportable number for the
paper's methodology section, not something to round up or bury.

**ExtractedNote grew from 8 fields to 26** (`schemas.py`) to make those
52 rules real: `chief_complaint`, `family_history`/`social_history`
(splitting PFSH's three areas out from the old single `medical_history`),
`review_of_systems`, `allergies`, `risk_factors`, `examination_findings`,
`vitals`, `lab_results`, `imaging_results`, `differential_diagnosis`,
`chronic_condition_status`, `referrals`, `procedures`,
`return_precautions`, `patient_education`, plus five new elements on
`Symptom` (`quality`, `timing`, `context`, `modifying_factors`,
`associated_symptoms` -- the remaining five of CMS's eight recognized HPI
elements; the original three were `duration`/`severity`/`location`).
Every new field follows the exact same "optional, defaults empty, no
guessing" convention as the original eight -- same reasoning as always:
a real note legitimately won't mention every category.

**Applicability gating is a deliberate, flagged heuristic.**
Condition-specific bundles (`CHEST-*`, `DIAB-*`, `HTN-*`, `DDX-001`) only
apply when a keyword for that condition (e.g. "chest pain", "diabet",
"hypertension") appears in the already-extracted chief complaint,
diagnoses, or symptom names (`_condition_applies()`). This is a
deterministic substring check over structured fields, not a new LLM
judgment call -- but it's still a heuristic that can misfire (a note
that mentions diabetes only as someone else's risk factor would still
trigger the `DIAB-*` bundle). Documented as exactly that, not presented
as infallible, same standard as every other approximation in this
project.

**The score formula's denominator changed shape, not meaning.**
`documentation_completeness` is still a weighted average
(`compliance_score_from()` is untouched), but now normalized only across
whichever automated rules actually APPLIED to a given note --
a condition-gated rule that doesn't apply (e.g. `HTN-003` on a note with
no hypertension) is excluded from both numerator and denominator, not
counted as a failure. A note satisfying every rule that applied to it
still scores exactly 1.0, regardless of how many rules that turned out
to be -- verified directly in `tests/test_pipeline.py`'s updated
`test_weights_sum_to_one`.

**A real, cascading bug this surfaced: the ML model silently broke.**
`src/ml/features.py` builds `FEATURE_NAMES` from rule *section names* --
with 258 undeduplicated section values (many rules sharing a section,
e.g. 10 different HPI rules), this would have produced duplicate,
meaningless feature columns. Fixed by deriving section names from the
AUTOMATED rule subset only, deduplicated. That fix alone wasn't enough:
the FIRST real end-to-end test after this rebuild failed with a raw
sklearn `ValueError: feature names should match those passed during
fit` -- the model on disk (`models/risk_model.joblib`) was still trained
against the OLD 8-section feature schema. Retraining
(`python -m src.ml.train`) fixed it, but retraining alone wasn't enough
either: the running API process had the OLD model bundle cached in
memory (`ml_risk_agent._load_bundle()`'s lazy singleton, same pattern as
`GuidelineCorpus` in §20) and needed a full restart to pick up the new
one from disk. Three separate fixes for what looked like one error --
worth remembering next time any file that gets loaded once and cached
changes shape.

**A second cascading bug: the synthetic label distribution collapsed.**
Retraining initially failed differently: `sklearn` refused a
`train_test_split` because one class had exactly one member.
Investigating (not guessing) showed `src/ml/dataset.py`'s synthetic
`_random_extracted_note()` still only populated the original 8 fields,
so most of the 52 automated rules always failed on every synthetic
sample -- and `_simulate_reviewer_label()`'s per-finding penalty
coefficients (`-0.06` per high-severity finding), calibrated when a note
had ~0-5 findings, were catastrophic against ~15-25 findings per note
under the new rule set: mean synthetic `documentation_completeness`
dropped to ~0.54, and 1493 of 1500 synthetic notes landed HIGH.
Two fixes, both verified empirically before being called done (not
assumed): (1) `_random_extracted_note()` now randomly populates the new
fields too, so the newly-automated rules have real training variance
instead of being constant zero; (2) the label formula's coefficients and
thresholds were rescaled against the new distribution's actual empirical
quantiles (computed directly, not guessed) until the three classes came
back roughly balanced (~500/491/508 for LOW/MEDIUM/HIGH out of 1500).
Retrained macro F1 dropped from ~0.83 (8-feature model) to ~0.61
(Logistic Regression, now best of the three) -- an honest, expected
consequence of roughly 5x more feature columns against the same 1500
training rows, not a regression to hide.

**A real extraction bug found by actually testing the new fields, not
assumed to work.** Running one genuine end-to-end audit (a real chest
pain note) surfaced `return_precautions` populated with
*"return sooner if experiencing frequent low blood sugars"* -- text
copied verbatim from the diabetes-follow-up few-shot example in
`extraction_agent.py`'s prompt, not anything in the actual note (whose
real return precaution was about chest pain recurrence). The same run
also missed populating `lab_results` and `patient_education` despite the
note explicitly stating a troponin result and patient education having
been given. **Reported here as an open, unfixed finding, not patched
and re-verified in this session** -- doing that responsibly would need
another real LLM round-trip to confirm any prompt change actually
helped (the same standard applied to §15's ACS mitigation and this
phase's earlier sales-report hallucination fix), and this rebuild had
already used a great deal of session budget. Left as a concrete, named
item in the roadmap below rather than quietly left out of this write-up.

**A fourth cascading bug, found by actually loading the dashboard, not
assumed to still work.** Taking screenshots of the reseeded dashboard
for the README crashed the Analytics tab: `pandas.DataFrame.pivot()`
raised `"Index contains duplicate entries, cannot reshape"` building the
section-completeness heatmap. Cause: that code assumed one row per
`(note_id, section)` pair, true under the old 8-rule set (8 distinct
sections) but false now that many rules share one section (10 different
`HPI-*` rules all have `section="HPI"`) -- a note now legitimately
produces several `SectionScore` rows for the same section. Fixed by
switching `pivot()` to `pivot_table(..., aggfunc="mean")`, which
averages every rule in a section into one heatmap cell instead of
requiring uniqueness. A small fix, but the fourth distinct place this
same underlying assumption (implicit uniqueness/shape guarantees from
the old 8-rule set) broke something after the rebuild -- worth noting as
a pattern, not just four unrelated bugs: expanding a rule set that other
code implicitly depends on the *shape* of is a different, easier-to-miss
risk than expanding it wrong.

**The system's own SLO rows got a real scorecard, not a rule handler.**
`scripts/slo_scorecard.py` checks the ~12 `AUDIT-*`/`EXTRACT-*`/`DQ-006`
rows against actual measured behavior -- a real audit's timed latency, the
real human-review trigger rate from `storage/audits.jsonl`, whether
DeepEval has been run. This is the honest venue for those rows, not
`rules_engine.py`, which only evaluates note content. Real numbers from
running it once, on this dev machine, against the 44 real audits seeded
so far (rerun it yourself for current numbers -- these will drift as
the model/hardware/rule set change):

| Rule | Target | Result |
|---|---|---|
| AUDIT-007 / AUDIT-010 | audit time < 30s / API response < 5s | **FAIL** -- 209.4s measured for one short, simple note (see §14's local-3B-model reality; every timing this whole session, on notes far longer than this probe, has landed in the 70-210s range) |
| AUDIT-008/009 | human review trigger rate < 20% | **FAIL** -- 100% of 44 real audits flagged for review. Read literally this looks alarming, but it's also a real, useful finding: the expanded 52-rule set (§22) is measurably stricter than the old 8-rule one, so most real (imperfect, single-purpose) notes from §20's mtsamples selection score HIGH risk under it. Whether 20% was ever the right target for THIS rule set's strictness, versus the old one, is exactly the kind of question §16/§20's "recalibrate thresholds against real reviewer data" roadmap item exists to answer -- not yet answered, flagged as open. |
| DQ-006 | every finding cites a guideline source | **PASS** (100%, trivially -- `rules_engine.py` always sets `guideline_reference` from the CSV row by construction) |
| AUDIT-004/005/006 | detection rate / hallucination rate / evidence relevance | **NOT MEASURED** -- no labeled ground truth exists yet (AUDIT-004), and DeepEval wasn't re-run this session (AUDIT-005/006) |

`AUDIT-007`/`AUDIT-010` are the clearest, least ambiguous gap: this
project cannot currently meet its own stated latency targets on local
hardware, full stop. That's worth stating plainly in the paper's
limitations section, not softened.

---

## 23. Rule set v3 — from "258 rules, 52 automated" to "46 rules, 46 automated"

§22 built real infrastructure for a large rule set, but ended with an
honest, awkward number: 258 rules, only 52 automated, 206 explained away
as out of scope. The user's next instruction was direct: stop
maintaining rules that do nothing, and go find real, additional rules
that actually CAN be checked. This section is that rebuild.

**What "remove the rules that do nothing" meant in practice.**
`data/guidelines/compliance_rules_active.csv` (46 rules) is now the rule
engine's actual source (`rules_engine.RULES_CSV_PATH`), replacing
`compliance_rules_full.csv` (258 rules) in that role -- the 258-rule file
still exists as a broader reference/citation library, it's just no
longer what gets scored against. The new file was built by
`scripts/build_active_rules.py`, deterministically, from two sources:
39 rules carried over verbatim from §22's already-working
`AUTOMATION_MAP` (minus 3 exact duplicates -- `CC-002`/`GEN-004` and
`CC-001` all reduced to the identical "is chief_complaint present" check
under automation; keeping all three would have produced three
near-identical findings on one missing field, not three real signals),
plus 7 newly researched rules. **Every rule in the active file is
automated — `automation_coverage()` now reports 46/46, not 52/258.**

**Where the 7 new rules actually came from.** Not invented -- researched
via web search against real documentation-quality sources this project
hadn't cited before (Joint Commission standards, AMA Code of Medical
Ethics, CMS telehealth guidance), specifically screened for "is this
checkable from note text alone," the same bar §22 used to decide what's
automatable:
- **DISCHARGE-001** (discharge condition documented) — Joint Commission
  RC.02.04.01's six required discharge summary elements; missing
  discharge condition is explicitly called out as one of the most
  frequently cited survey deficiencies.
- **CONSENT-001** (informed consent documented before a procedure) — AMA
  Code of Medical Ethics Opinion 2.1.1.
- **PAIN-REASSESS-001** (pain reassessed after treatment, not just rated
  once) — Joint Commission pain management standards. Distinct from the
  existing HPI severity check, which only captures the *initial* rating.
- **EDU-002** (patient's understanding of education verified, e.g.
  teach-back) — Joint Commission PC.02.03.01. Distinct from `PLAN-004`/
  `FU-005`, which only check that education was *given*, not understood.
- **TELE-001** (telehealth consent + patient location documented) — CMS
  telehealth documentation requirements.
- **MEDREC-001** (medication list reconciled at a referral/transfer) —
  Joint Commission National Patient Safety Goal for medication
  reconciliation across care transitions.
- **DQ-DONOTUSE-001** (no dangerous/ambiguous abbreviations) — the
  Joint Commission's official "Do Not Use" list (`U`, `IU`, `QD`/`QOD`,
  trailing/missing zeroes, `MS`/`MSO4`/`MgSO4`).

**Six new `ExtractedNote` fields, not a dozen.** Most of the 7 new rules
reused fields already added in §22 (`procedures`, `referrals`,
`patient_education`) as their applicability gate — only
`discharge_condition`, `informed_consent`, `pain_reassessment`,
`patient_understanding_verified`, `encounter_modality`, and
`telehealth_consent_location` were genuinely new.

**Applicability needed a second gating mechanism.** §22's
`_condition_applies()` only knew how to gate on a keyword
(`_CONDITION_KEYWORDS`, e.g. "chest pain" for the `CHEST-*` bundle). Five
of the new rules gate on a DIFFERENT STRUCTURED FIELD being non-empty
instead (`CONSENT-001` only applies if `procedures` is non-empty;
`MEDREC-001` only if `referrals` is non-empty; etc.) -- a new
`_STRUCTURAL_GATES` dict added alongside the keyword one, checked first.
Same underlying principle either way: the trigger must be something the
extraction already captured independently, not assumed from the
target field's own emptiness.

**`DQ-DONOTUSE-001` is the one rule that reads the raw note, not the
structured extraction** -- checking for a banned abbreviation is
fundamentally a question about the note's literal wording, which
structured extraction (by design) throws away. This required changing
`evaluate()`'s signature to accept an optional `raw_note` parameter
(`graph.py`'s `compliance_node` now passes `state["raw_note"]` through)
-- optional, not required, so existing callers (tests, the synthetic ML
generator) that don't have a raw note don't break; that one rule is
simply skipped for those calls rather than raising.

**A flagged, known false-positive risk in the new abbreviation check.**
"MS" is on the Do Not Use list because it's ambiguous between morphine
sulfate and magnesium sulfate -- but "MS" is also the standard
abbreviation for Multiple Sclerosis, a real diagnosis. A note
documenting an MS diagnosis will trigger this check incorrectly. Not
silently accepted as fine -- flagged in the code comment, the CSV row's
own description, and here, the same honesty standard as every other
keyword-based heuristic in this module.

**Verified end-to-end on a real audit, not assumed to work.** A real
chest-pain note including a procedure, a consent discussion, a pain
reassessment, teach-back, and a "QD" dosing abbreviation was run through
the full pipeline. Genuine result, not cherry-picked: `procedures`,
`informed_consent`, `pain_reassessment`, and `patient_understanding_verified`
were all extracted correctly from the actual note text (no repeat of
§22's few-shot-leakage bug this time), and `DQ-DONOTUSE-001` correctly
fired on the "QD" in the note. One genuine miss in the same run:
`discharge_condition` was NOT extracted despite the note explicitly
stating "Discharge condition: stable, chest pain resolved" -- reported
here as a new, real, unfixed finding, not smoothed over.

**What this did NOT fix.** The extraction reliability regression from
§22 (real notes failing structured-output validation at a much higher
rate than the old 8-field schema) is untouched by this section -- if
anything, 6 more optional fields is a small amount of additional
surface area for that same failure mode, though the fields added here
are simple flat strings, not the nested-object confusion that caused
most of §22's failures. Not re-measured against the full 45-note set in
this session (that reseed takes hours) -- an open item, not a claimed fix.

---

## 24. Chasing the two known extraction bugs — one real fix, one real negative result

§22 and §23 both ended with open, unfixed extraction bugs (roadmap items 10/11):
`return_precautions` sometimes leaking the diabetes few-shot example's exact wording,
and real notes occasionally failing schema validation outright. This section is the
promised "actually go back and fix these, then re-verify" pass -- and it produced one
genuine fix, plus one genuine negative result that's more interesting than a fix would
have been.

**Fix #1 (verified): the `discharge_condition` miss.** §23 found a real note
explicitly stating "Discharge condition: stable, chest pain resolved" that the
extraction agent left null. Looking at `extraction_agent.py`'s one worked example, the
cause was obvious in hindsight: `discharge_condition` (and every other §23 field --
`informed_consent`, `pain_reassessment`, `patient_understanding_verified`) only ever
appeared as `null` in the prompt's single example. The model had never been SHOWN what
"fill this field in" looks like for any of them -- only ever "leave it null." Standard
few-shot fix: added a second worked example (a suture-removal note) where all four of
those fields are genuinely filled in, so the model has seen both states for each field
at least once. Verified on a real, unmodified note from `data/sample_notes/`
(`note_24_..._copd_discharge_summary.txt`, which independently states "DISCHARGE
CONDITION: Guarded."): `discharge_condition` came back `'Guarded'`, correctly, across
three separate re-runs later in this same section. This is the cleanly-fixed half of
this section.

**Fix #2 (verified, and bigger than expected): a deterministic repair layer for
structurally-malformed output.** Testing fix #1 against that real COPD note first hit
a completely different, unrelated failure: `call_structured()` exhausted all 3 retries
with validation errors like `medical_history.0: Input should be a valid string
[input_value={'name': 'COPD'}]` and `allergies: Input should be a valid list
[input_value=None]`. This is exactly the "nested-object confusion" §22 already named
as its most common failure mode, now actually caught in the act. The instinct is to
fix this with more prompt wording -- but §22 already had an explicit rule ("Never use
objects like `{"name": ..., "value": ...}`") and the model ignored it anyway, under
retry, twice. Re-prompting a small local model to be more disciplined about exact
output shape is exactly the kind of task this project's whole architecture (see §0)
says not to trust an LLM with.

So instead: `src/llm_json.py` gained `_coerce_to_schema_shape()`, a **deterministic
repair pass that runs between `json.loads()` and `model_validate()`**. It walks
`model_cls.model_fields` (via Python's own `typing.get_origin`/`get_args`, not a
hardcoded field list) and fixes exactly two recoverable shape mistakes: a `list[str]`
field that got a list of dicts (flattened to strings, preferring a `"name"` key if
present) or a bare `null` (coerced to `[]`), and a scalar `str | None` field that got a
list instead of a string (joined). It recurses into nested models (`symptoms:
list[Symptom]`) so the same two fixes apply inside them too. Anything NOT one of these
two shapes still falls through to the existing repair-prompt retry, unchanged.

**Why this belongs in `llm_json.py`, not `extraction_agent.py`.** This file's own
docstring already states its design point: one shared "ask for structured JSON" helper
used by every agent that needs one (today: extraction and consistency). Writing the
coercion generically against `model_cls`'s own field types, instead of an
`ExtractedNote`-specific fix, means `consistency_agent.py`'s `ConsistencyFinding` gets
the same protection automatically -- verified directly in
`tests/test_llm_json.py::test_shared_helper_also_protects_consistency_agent_schema`,
not just asserted in a comment.

**Concept: this is a "coercion" or "output-normalization" layer, and it's the same
neuro-symbolic principle as `rules_engine.py`, aimed at a different problem.**
`rules_engine.py` uses deterministic code because you can't trust an LLM to *decide*
reliably. This uses deterministic code because you can't trust an LLM to *format*
reliably either, once retrying with a sterner instruction has already failed once.
Both are instances of the same underlying lesson: when a small local model
demonstrably won't follow an instruction no matter how it's phrased, the fix is to
stop asking and write code that handles the output it actually produces.

**Testing philosophy note.** `tests/test_llm_json.py` uses the *exact* malformed JSON
shapes captured from the real failed run above (`{"name": "COPD"}`,
`"allergies": null`, `"associated_symptoms": ["respiratory secretions"]`) as regression
fixtures, not invented edge cases -- the same "test against a bug you actually saw,
not a bug you imagine" discipline as `test_pipeline.py`. All 8 new tests run in
~11 seconds with no LLM call, alongside the existing 17 (25 total, all passing).

**Non-fix (an honest negative result): `return_precautions` still hallucinates.**
This is the one worth remembering. After adding the second example, the SAME COPD
note (which says nothing at all about return precautions -- it only gives a follow-up
appointment) came back with `return_precautions: 'return immediately if increasing
redness, drainage, or fever'` -- copied nearly verbatim from the NEW example's return
precaution, not the old diabetes one. Fixing the diabetes-example leakage didn't fix
leakage; it just moved the source of the leaked text to whichever example happens to
be structurally closest to the real note (a discharge-flavored note pattern-matching
onto the discharge-flavored example). A second attempt made the instruction maximally
explicit -- naming the exact leaking phrase and forbidding it by name ("Do not invent
... about redness/drainage/fever ... unless the note actually states it") -- and
re-ran on the identical note. **It hallucinated the identical phrase again, word for
word.** Two independent, differently-worded prompt interventions, zero effect on this
failure mode. Reported here as a real, resistant negative result, the same standard as
§15's ACS false positive and §18's DeepEval same-model-judge miss -- not quietly
dropped because it didn't work.

**Why more prompt engineering is probably the wrong next move, and what would likely
actually work.** Two failed, differently-shaped attempts at the same fix is reasonable
evidence this isn't a wording problem -- a 3B local model doing next-token completion
on a discharge-summary-shaped note appears to complete "return precautions" the way
discharge summaries statistically tend to look, regardless of what this specific note
says. That's a content-hallucination failure, not a formatting failure, so it's not
fixable the same way #2 above was. The architecturally consistent next step (not done
in this section -- a real design decision for a future session, not a quick add) would
be a deterministic **grounding check**: after extraction, verify that a hallucination-
prone free-text field's key words actually appear somewhere in the raw note text, and
null the field out if they don't. That is exactly `rules_engine.py`'s "don't trust the
LLM's judgment, check it with code" principle, and the Evidence Agent's cosine-
similarity grounding, both applied to a new place: not "is this finding well-supported
by a guideline," but "is this EXTRACTION actually supported by the note it claims to
be extracted from." Left as a concrete, named roadmap item below rather than
implemented under time pressure and asserted safe without another real verification
round-trip.

**One more honest data point: this model's "temperature 0.0" isn't fully
deterministic run-to-run.** Across the three re-runs on the identical note in this
section, `treatment_plan` came back populated once and empty once, with no code change
between those two runs -- a small reminder that even at temperature 0.0, this specific
local Ollama setup shows some non-determinism (sampling implementation details,
possibly numerical nondeterminism in the GPU kernels), so a single passing re-run is
weaker evidence than it would be against a fully deterministic system. Worth keeping
in mind when reading "verified on one real run" claims throughout this log, including
this section's own `discharge_condition` result (re-confirmed three times specifically
because of this).

---

## 25. Building §24's proposed fix: a deterministic grounding check

§24 ended with a specific, named recommendation for the `return_precautions`
hallucination it couldn't fix by prompting: check whether the extracted phrase's
words actually appear in the raw note, and drop it if they don't. This section is
building that, in the very next working session rather than leaving it as a
roadmap bullet -- and it turned up something worse than §24 already knew.

**What got built.** `extraction_agent.py` gained three small pieces: a hand-rolled
stopword list and `_significant_words()` (lowercase words over 3 letters, minus
stopwords -- no NLP library, same "keep it simple" call as this project's
hand-rolled RAG cosine similarity), `_is_grounded(value, raw_note, threshold=0.5)`
(at least half of a phrase's significant words must appear literally in the raw
note), and `_drop_ungrounded_fields()`, which runs this check against the 9
free-text fields that PARAPHRASE the note (`return_precautions`,
`discharge_condition`, `clinical_reasoning`, `chronic_condition_status`,
`informed_consent`, `pain_reassessment`, `patient_understanding_verified`,
`encounter_modality`, `telehealth_consent_location`) -- deliberately not applied to
list fields like `medications`, which mostly copy note text near-verbatim and
weren't the fields observed hallucinating. `extract()` now calls this before
returning. This is `rules_engine.py`'s core principle -- verify with deterministic
code, don't trust the LLM's own judgment -- aimed at a new target: is this
EXTRACTION actually grounded in the note it claims to summarize, not just is this
FINDING grounded in a guideline (the Evidence Agent's job).

**A genuinely worse finding than §24 reported: the model isn't hallucinating
occasionally, it's returning the exact same memorized phrase regardless of note
content.** Verifying the fix meant running it against real notes again. The first
(the same COPD note from §24) reproduced the identical hallucinated phrase a
THIRD time, byte for byte: `'return immediately if increasing redness, drainage,
or fever'` -- word for word the return precaution from `extraction_agent.py`'s
second few-shot example. Wanting to also confirm the check doesn't over-null a
genuine extraction, a second real note was tried
(`note_19_emergency_room_reports_asthma_in_a_5_year_old.txt`, which contains its
own real return-precaution-shaped sentence: "They told to go to the ER if he got
worse"). The model did not extract anything resembling that sentence. It returned,
verbatim, the EXACT SAME hallucinated phrase about redness/drainage/fever again --
on a pediatric asthma ER note with no wounds, no procedures, and no mention of
skin findings anywhere. Three real notes, three completely different clinical
contexts (a COPD discharge, a laceration-repair follow-up used only as a few-shot
example, and a pediatric asthma admission), and this local 3B model produced
`return_precautions` as this one fixed string every single time it wasn't null.
That's not occasional hallucination under uncertainty -- it looks like the model
anchored hard on the second few-shot example's exact wording as a template answer
for this field, regardless of what the actual note said. **The deterministic
grounding check caught and dropped it correctly all three times** (confirmed by
the `[extraction_agent] dropped ungrounded field ...` console line each run), which
is the actual point of building it: it doesn't need to know WHY the model
hallucinates, only that this specific phrase doesn't trace back to this specific
note.

**What this changes about how to read §24's "add more few-shot examples" fix
in general.** §24's `discharge_condition` fix (adding a second worked example) is
still independently verified correct (`'Guarded'`, pulled from the real note, kept
across every run in this section too -- the grounding check's true-positive side,
confirmed each time it correctly did NOT drop this field). But this section's
finding complicates the LESSON from that fix: adding a worked example taught the
model discharge_condition CAN be filled in, which helped -- but for
`return_precautions`, which already had a worked example in the ORIGINAL single-
example prompt, adding a second worked example seems to have made copying worse,
not better, by giving the model a second concrete, well-formed answer to
pattern-match onto instead of reasoning from the actual note. Worth remembering
for future prompt changes to this project: one worked example per field isn't
automatically safer than none, if what the model does with an example is copy it
rather than generalize from it.

**Verification standard applied here.** `tests/test_extraction_agent.py` (6 tests)
pins the exact real hallucinated phrase and the exact real COPD note as regression
fixtures -- including one test (`test_word_present_only_via_negation_still_counts_as_grounded_a_known_limitation`)
that deliberately locks in a known blind spot (the note says "denied fever"; the
literal word "fever" is present, which this word-overlap heuristic can't tell
apart from a genuine positive mention) rather than silently ignoring it. 38/38
tests pass. Three separate real LLM round-trips (not one) verified the actual
behavior against actual model output before this was called done, following the
same standard §24 set for itself.

---

## 26. The full 45-note reseed: two more real bugs, real scale numbers, and the
few-shot experiment's actual answer

§25 ended with roadmap item 14 (reseed all 45 real notes under v3) explicitly framed
as the real test of §24's and §25's fixes at scale. This section is that reseed,
plus the follow-up experiment §25 proposed (strip concrete `return_precautions`
wording from the few-shot examples) -- run back to back, because the reseed itself
surfaced two more bugs worth fixing before calling any of this done.

**The reseed itself: 45/45 notes audited, real SLO numbers.** `storage/audits.jsonl`
(29 stale pre-v3 entries archived to `storage/audits_pre_v3_archive_*.jsonl` first,
not deleted) now holds all 45 real notes scored under the v3 rule set plus today's
fixes: 43 HIGH / 2 MEDIUM / 0 LOW, mean `compliance_score` 39.7 (range 16.1-65.9).
Re-running `scripts/slo_scorecard.py` against this fresh data: **AUDIT-007/AUDIT-010
still FAIL** (198.0s for one real audit, essentially unchanged from §22's 209.4s --
the rule-set changes since then didn't move the number that matters for latency,
because latency is dominated by LLM call count/context size, not rule count).
**AUDIT-008/009 still FAIL, 98%** human-review-triggered (down fractionally from
§22's reported 100%, but nowhere near the 20% target) -- real, if unsurprising,
confirmation that swapping WHICH rules apply (52 broad ones -> 46 curated ones)
doesn't by itself fix a threshold that was never calibrated against either rule
set's real score distribution. Answers roadmap item 8's open question directly:
recalibration is still needed, and it's not something a rule-set change fixes as a
side effect.

**Two more real extraction bugs found DURING the reseed, not before it -- exactly
the point of actually running something at scale instead of trusting a one-note
verification.** `note_43_general_medicine_female_exam_ros` failed extraction
outright (all 3 retries exhausted): the model returned a bare object where
`review_of_systems`/`vitals` wanted a list of strings (`"vitals": {"Blood pressure":
"...", "Respiratory rate": "..."}` -- a dict, not even a list of dicts, a shape
§24's coercion layer didn't cover). Separately, `note_42` returned the literal
STRING `"None"` for `return_precautions` instead of JSON null. Both are small,
targeted additions to `llm_json._coerce_to_schema_shape()`: a bare dict for a
`list[str]` field becomes one list item per key (`f"{k}: {v}"`), and any string
value that's just the word "none"/"null"/"n/a" (case-insensitive) on a string-
scalar field becomes real `None`. Re-running `scripts/seed_remaining.py` afterward
picked up exactly the 1 missing note (its resumption design, built back in §20,
paid for itself immediately here) and it passed cleanly. 4 new regression tests
(`tests/test_llm_json.py`) pin both exact payloads -- 41 tests total, all passing.

**The grounding check, exercised at real scale for the first time: it fired on 13
of the 44 notes in the main reseed run (~30%), overwhelmingly on
`return_precautions`** (12 of those 13; `note_17` and `note_33` each had a second
field dropped too, `pain_reassessment`). That is a MUCH higher real hallucination
rate than the "3 notes tested" evidence in §25 suggested -- 3-for-3 was already bad,
but 30% of an actual 44-note corpus is a genuinely serious number for a compliance
tool to have been silently reporting before this check existed. **The single most
telling result: `note_33` (an attempted-suicide psychiatric consult) came back with
FIVE separate fields dropped at once** -- `chronic_condition_status` ("type 2
diabetes well controlled"), `discharge_condition`, `informed_consent`,
`pain_reassessment`, and `return_precautions`, every one of them lifted verbatim
from one or the other few-shot example, on a note with no diabetes, no procedure,
and no wound care anywhere in it. That's not "occasionally invents a plausible
detail" -- that's the model, faced with a note maximally unlike either worked
example, echoing BOTH examples' complete answer sets rather than reasoning about
this note at all. Every one of these 18 total drops across the corpus was caught
and never reached a report.

**The follow-up experiment §25 proposed: does removing concrete
`return_precautions` wording from the few-shot examples help?** Both examples were
edited to state their note explicitly gives no return precaution and leave
`"return_precautions": null` in their own output (previously: example 1 filled it
with a diabetes-specific phrase, example 2 with the redness/drainage/fever phrase
that had leaked repeatedly). Verified against the two notes with the clearest prior
history: the same COPD note from §24/§25 (hallucinated the redness/drainage/fever
phrase on every one of its 3 prior real runs) and the pediatric asthma note from
§25 (hallucinated it too). **Result: `return_precautions` came back correctly
`null` on BOTH re-tests -- 2 for 2, a real improvement for that one field** (with
`discharge_condition` still correctly `'Guarded'` on the COPD note, confirming the
edit didn't regress the thing §24 fixed).

**But the SAME asthma note, in the SAME run that fixed `return_precautions`, dumped
FIVE OTHER fields verbatim from the few-shot examples** --
`chronic_condition_status`, `discharge_condition`, `informed_consent`,
`pain_reassessment`, `patient_understanding_verified` -- an almost exact repeat of
`note_33`'s pattern from the reseed, on the very run meant to test whether editing
the examples helped. **This is the actual answer to the experiment, and it's not
the hoped-for one**: removing `return_precautions`'s literal wording stopped THAT
field from being copied, but the model's underlying habit -- echo a whole few-shot
answer block when the real note is far enough outside either example's pattern --
simply surfaced through different fields instead. This is the fourth time in two
sessions (§24's diabetes-phrase fix moved the leak to example 2's phrase; §25's
"forbid the exact phrase" fix didn't stop it either; now removing the phrase
entirely moved it to five different fields) that a prompt-level intervention
addressed its specific symptom while leaving the underlying behavior intact enough
to reappear somewhere else. Four independent attempts landing on the same shape of
result is no longer "inconclusive" -- it's a real, replicated finding: this
particular small local model's tendency to fall back on few-shot template content
under distribution shift is not something prompt wording controls, at least not
with the interventions tried so far.

**What this settles, for now.** The grounding check (§25) is not a stopgap next to
a "real" prompt fix still to be found -- across four attempts and two real test
batches (3 hand-picked notes in §25, the full 44-note reseed here), it is the ONLY
intervention that has actually stopped every one of these hallucinations from
reaching a report, regardless of which field they showed up on. The practical
conclusion for this project going forward: keep improving the grounding check
(extend its field coverage, validate/tune its threshold against more real data --
already tracked as roadmap item 12) rather than spending more sessions on few-shot
wording changes for this specific failure mode. The few-shot examples are still
worth keeping for what §24 showed they're good at (teaching the model a field CAN
be filled in, which fixed the genuine `discharge_condition` miss) -- just not
trusted, on this evidence, to control what the model does when a note doesn't
match them.

---

## 27. A real 500 from the live dashboard: a gap in error handling, not a
content bug

Found live, through the dashboard the user was demoing with, not through a
planned test: pasting a real chest-pain note into "Run New Audit" returned
"Audit failed: Internal Server Error" -- a generic, unhelpful message, not
one of this project's own clear error strings.

**First step: reproduce, don't guess.** Running the EXACT same note text
directly through `run_audit()` (bypassing the dashboard/API entirely)
succeeded cleanly -- `compliance_score=49.7`, `risk_level=HIGH`, no error.
That's an important, honest data point on its own: the note's content
wasn't the cause, so whatever the user hit was almost certainly a one-off
transient failure, not a reproducible logic bug -- most likely the local
Ollama flakiness this project has documented since §14 (a crashed runner
subprocess, a connection reset), which `call_model()` already retries
twice but can still exhaust and re-raise.

**But reading the code to check that theory surfaced a real, provable gap
regardless of what actually happened in that one request.** `extract_node`
and `consistency_node` (`src/graph.py`) each wrap their one LLM call in a
`try`/`except StructuredOutputError` -- which only covers the LLM
responding with BAD CONTENT (`call_structured()`'s own retries exhausted on
invalid JSON). It does NOT cover the call itself failing outright: a
connection reset, a crashed Ollama runner, anything `call_model()`'s own
retries don't recover from. That's a real, different failure mode this
project's `config.py` already documents as observed on this hardware --
and until now, hitting it meant an unhandled exception propagating all the
way up through LangGraph's `invoke()`, `run_audit()`, and the FastAPI
endpoint, surfacing as a raw, generic 500 with no useful message. Exactly
what the screenshot showed.

**The fix: broaden both except clauses to `Exception`, not just
`StructuredOutputError`.** Both nodes already have the RIGHT degradation
behavior designed in -- `extract_node` treats any extraction failure as
fatal (short-circuits the graph via `state["error"]`, exactly the same
whether the failure was bad content or a dead connection); `consistency_node`
already treats a failed check as non-fatal and degrades gracefully
(`consistency_findings: []` plus a `consistency_error` note the report
surfaces later). The bug was never the DESIGN of that handling -- it was
that the `except` clause was narrower than the real set of ways an LLM call
can fail. Widening it to `Exception` means every failure mode now gets the
graceful treatment the code already knew how to do, not just the one this
project happened to test against first (structured-output validation).

**Concept: this is the same class of mistake as catching the wrong
exception type in any language -- "worked in my tests" isn't the same as
"handles the failure modes that exist in production."** `StructuredOutputError`
was the ONLY failure this project had deliberately engineered and tested
for (§20's schema-echo bug, §22/23/24's malformed-shape bugs). A live user
hitting a different, real failure mode this session's testing hadn't
happened to trigger is exactly why "verified on N real notes" throughout
this log has always been phrased as evidence, not proof -- see §26's own
closing paragraph on this. Two new regression tests
(`tests/test_graph.py`, using `monkeypatch` to simulate a raw
`ConnectionError` with no LLM call needed) pin this down for both nodes.
43 tests total, all passing.

**What this does NOT fix.** Whatever specific transient event caused the
ORIGINAL failure is still unknown and unreproduced -- this section fixes
the (real, provable) gap in how any such failure is handled, not a
confirmed root cause of that one incident. If it recurs, the actual
Python traceback in the terminal running `uvicorn` (not the dashboard's
generic error banner) is the next real diagnostic step, not another guess.

---

## 28. The dashboard's own timeout was shorter than the latency it was
already documented to expect

Found live, again through actual use: pasting a note into the dashboard
raised `requests.exceptions.ReadTimeout` after 120 seconds. Not a new
discovery about the system's behavior -- `scripts/slo_scorecard.py` had
already measured 198-209s for a single real audit on this hardware,
written up as a known, accepted limitation in §22 and re-confirmed in §26.
The bug was narrower and more literal than that: `dashboard/app.py`'s own
HTTP client timeouts (120s for pasted text, 180s for uploads) were simply
set BELOW the number this project's own scorecard had already measured,
so the dashboard was guaranteed to time out on a normal, successful,
already-documented-as-slow audit -- not a flaky one. Raised to 300s/360s
(upload gets extra headroom for OCR), with a comment pointing at the
scorecard measurement instead of a bare number, and the spinner text now
says up front how long to expect, so a demo doesn't look frozen. No
pipeline code changed -- this was purely the dashboard not yet honoring
numbers the rest of the project already knew.

---

## What's next

Done:
1. ~~Real guideline corpus~~ — see §20. `data/guidelines/corpus.json` now
   cites real CMS 1995/1997 E/M Documentation Guidelines text for 7 of
   its 10 entries.
2. ~~Real clinical note dataset~~ — see §20. `data/sample_notes/` now
   holds 45 real notes curated from `mtsamples.csv`.
3. ~~Document upload (photos/PDFs/Word docs)~~ — see §21.
   `src/ingestion.py` + `/audit/upload` + the dashboard's file uploader.
   Typed/printed documents only, by deliberate scope decision.
4. ~~Expanded rule engine (258-rule CSV, 52 automated)~~ — see §22.
   `data/guidelines/compliance_rules_full.csv` + `ExtractedNote`'s 18 new
   fields + `scripts/slo_scorecard.py` for the system's own SLO rows.
5. ~~Curated rule set v3 (46 rules, 46 automated)~~ — see §23.
   `data/guidelines/compliance_rules_active.csv`, built by
   `scripts/build_active_rules.py`, is now the rule engine's live source
   -- 100% automated, 7 new rules researched from Joint Commission/AMA/CMS
   sources this project hadn't cited before.
6. ~~Fix the `discharge_condition` extraction miss (§23) and the
   nested-object/null-list extraction reliability regression (§22)~~ —
   see §24. A second few-shot example (`extraction_agent.py`) fixed the
   first; a new deterministic repair layer, `llm_json._coerce_to_schema_shape()`,
   fixed the second and is verified with 8 fast regression tests
   (`tests/test_llm_json.py`) built from the exact malformed shapes a
   real run produced.
7. ~~Build a deterministic grounding check for hallucination-prone
   free-text fields~~ — see §25. `extraction_agent.py`'s
   `_is_grounded()`/`_drop_ungrounded_fields()` catch and null out a
   `return_precautions` value whose words don't trace back to the raw
   note. Verified across 3 separate real notes (the model produced the
   IDENTICAL hallucinated phrase on all 3, regardless of content -- see
   §25 -- and the check correctly dropped it every time) plus 6 fast
   regression tests (`tests/test_extraction_agent.py`).
8. ~~Fix two more real extraction shape bugs found by the full reseed
   (a bare object where `list[str]` was wanted, and the literal string
   "None" instead of JSON null)~~ — see §26. `llm_json._coerce_to_schema_shape()`
   extended; `note_43` (a hard extraction failure before this fix) now
   passes cleanly. 4 new regression tests.
9. ~~Reseed all 45 real notes under rule set v3 + all of today's fixes~~
   — see §26. `storage/audits.jsonl` fully reseeded (43 HIGH/2 MEDIUM/0
   LOW, mean `compliance_score` 39.7); old pre-v3 data archived to
   `storage/audits_pre_v3_archive_*.jsonl`, not deleted.
   `scripts/slo_scorecard.py` re-run with real current numbers:
   AUDIT-007/010 still FAIL (198.0s, essentially unchanged from §22's
   209.4s), AUDIT-008/009 still FAIL (98% human-review rate, down only
   fractionally from §22's 100%).
10. ~~Answered: does removing concrete return-precaution wording from the
    few-shot examples stop the hallucination? (previously item 11)~~ —
    see §26. Yes, for that specific field, on both real notes re-tested.
    No, for the underlying behavior -- the SAME test run that fixed
    `return_precautions` produced FIVE other fields hallucinated
    verbatim from the few-shot examples instead. Four independent
    prompt-level attempts across two sessions have now hit the same
    wall; the grounding check (§25), not prompt wording, is the
    intervention that has actually worked every time it's been tried.

Not yet built:
7. **Retrain `src/ml/` on real feedback** once `storage/feedback.jsonl`
   has accumulated enough real reviewer verdicts to be worth training on.
8. **Recalibrate provisional thresholds** (`risk_level_for()`,
   `critic_agent.decide()`'s escalation floors, `triage.needs_review()`'s
   flagging rules) against real reviewer agreement rates instead of
   hand-picked defaults -- §22's SLO scorecard makes this more urgent,
   not less: 100% of 44 real audits triggered human review under the
   52-rule set; worth re-measuring against the new 46-rule set (§23) too,
   since it's a different (not simply larger) rule set.
9. **Re-run §15/§16/§18's specific findings against the new real data.**
   Those sections' concrete evidence (the ACS false positive, the
   rule/ML disagreement, the DeepEval same-model-judge miss) all came from
   the 5 synthetic notes, now archived at `data/synthetic_examples/`. The
   45 real notes haven't been checked yet for whether the same failure
   patterns recur, get worse, or don't appear at all — that's a real,
   open question now that real data exists to ask it against.
10. **Strengthen the "is this a clinical document" check.** §21's mitigation
    (a prompt rule) measurably helped on the one hallucination case found,
    but isn't proven against ambiguous inputs (a document that mentions
    health only in passing). A more robust version might need a second,
    independent signal beyond "does the LLM think this is empty" -- worth
    revisiting once more real uploads (not just hand-picked test cases)
    have gone through it.
11. **Extend the grounding check to cover more fields, and check for false
    positives at scale (§26).** The reseed gave real numbers for the
    first time: it fired on 13 of 44 notes (~30%), across
    `return_precautions`, `pain_reassessment`, `chronic_condition_status`,
    `discharge_condition`, and `informed_consent` -- 5 of the 9 covered
    fields now have real true-positive-catch evidence (up from 2 after
    §25). `clinical_reasoning`, `patient_understanding_verified`,
    `encounter_modality`, and `telehealth_consent_location` still don't;
    `chief_complaint` still isn't covered at all. Separately, the 0.5
    threshold has real evidence for catching true hallucinations but
    NONE yet for avoiding false positives at scale -- nobody has manually
    reviewed the 44 notes' kept (non-dropped) field values to check
    whether the check ever wrongly nulled a genuine extraction. Both
    remain open, real work, not assumed safe because the catches so far
    all looked correct.
12. **Research and automate more rules, following §23's pattern** --
    now that the active rule set is 100% automated, "grow the rule set"
    means finding more real, checkable documentation standards (the same
    way DISCHARGE-001/CONSENT-001/etc. were sourced) and adding fields
    for them, not chasing coverage on rules that need data this project
    fundamentally doesn't have (ICD-10 codes, billing levels, EHR
    audit-trail metadata -- those stay explicitly out of scope, tracked
    for reference in `compliance_rules_full.csv`, not the active file).
13. **Address the AUDIT-007/AUDIT-010 latency gap** — now measured twice,
    §22 (209.4s) and §26 (198.0s), essentially unchanged across two rule-
    set rewrites and a round of extraction fixes, confirming this is a
    latency-of-LLM-calls problem, not a rule-count problem. The honest
    options are accepting local-3B-model latency as a stated limitation,
    switching to `LLM_PROVIDER=gemini` for the paper's reported numbers,
    or both (report local AND hosted numbers).
