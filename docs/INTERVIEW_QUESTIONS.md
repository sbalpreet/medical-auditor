# Interview / Viva Questions

Tied to actual decisions in this repo, not generic trivia — you should be
able to answer every one of these by pointing at a specific file/line.
Grouped by topic; grows as new agents/components are added. A short model
answer follows each question (in your own words for the actual
interview — don't recite).

---

## System design / architecture

**Q: Why did you split the pipeline into an Extraction Agent and a
Compliance Agent instead of one LLM call that reads a note and returns a
compliance score directly?**
> A: To separate perception (what does the note say — an LLM strength)
> from decision (does this satisfy the rule — best done deterministically).
> This directly addresses the base paper's finding that its own
> decision-making LLM step was sensitive to prompt framing and semantic
> triggers (specificity of only 36.1%). By making the decision step
> deterministic code (`rules_engine.py`), it's reproducible, unit-testable,
> and immune to that failure mode by construction, not by careful prompting.

**Q: Isn't a rule engine less flexible than an LLM judging compliance
directly?**
> A: Yes, deliberately. Flexibility is exactly what caused the base
> paper's instability. A rule engine trades some flexibility (it can only
> check what you've encoded as a rule) for reproducibility and
> auditability — which matters more in a compliance/audit context, where
> a false negative or an unexplainable decision has real consequences.
> The LLM's flexibility is still used, just narrowed to extraction, where
> the "right answer" is well-defined (what's literally in the text) rather
> than judgment-based.

**Q: Why build the Coordinator in LangGraph when you only have two nodes
right now?**
> A: The Phase 2 architecture isn't linear — Consistency and Evidence
> agents both depend on the extraction output but not on each other, so
> they're parallel branches that fan into a Critic node. Building the
> state contract (`AuditState`) and graph structure correctly now means
> adding those nodes later is additive, not a rewrite. It also sets up
> LangSmith tracing for free later.

**Q: What's the difference between LangChain and LangGraph, and why do
you need both?**
> A: LangChain provides the LLM client abstractions, prompt/message
> types, and integrations (`langchain-ollama`, structured output helpers).
> LangGraph is an orchestration layer on top — a state machine where nodes
> are functions and edges define control flow, supporting branching,
> parallelism, and cycles that a simple chained sequence of function calls
> doesn't give you for free (retries, conditional routing, fan-out/fan-in).

---

## LLMs / prompting

**Q: What is "schema-driven prompting" and where did you use it?**
> A: Generating the prompt's schema description directly from the
> Pydantic model (`ExtractedNote.model_json_schema()`) instead of hand-
> writing it, so the prompt can never drift out of sync with what the
> validator will actually accept. See `extraction_agent.py:SCHEMA_HINT`.

**Q: Your extraction agent runs on a 3B local model. What problems does
that cause, and how did you handle them?**
> A: Small models are less reliable at strict instruction-following —
> e.g., wrapping JSON in markdown fences, adding stray text, or emitting
> slightly malformed JSON. Rather than assume one-shot success, `extract()`
> implements a repair loop: on a parse/validation failure, it feeds the
> model its own broken output plus the exact error message and asks again
> (self-correction / reflection prompting), up to `max_retries` times.

**Q: What is "prompt sensitivity" / "semantic bias" in LLM-based
classification, and how does your design address it?**
> A: The phenomenon where a model's judgment shifts based on how a
> question is framed or which words appear in the input, independent of
> the actual underlying facts — the base paper found the word "sepsis"
> measurably swayed its classifier. Because this project never asks an
> LLM to classify compliance directly (that's rule-engine code), the
> pipeline's decision layer has no prompt to be sensitive to.

**Q: Where does an LLM still influence the final report, and why is that
safe?**
> A: `compliance_agent.narrate()` — it writes the human-readable summary
> paragraph. It's given the already-computed score/risk/findings as fixed
> input and instructed not to add to them. Even if it hallucinated a
> stylistic embellishment, it structurally cannot change the score or
> invent a new finding, because those aren't generated inside that call.

**Q: What's the difference between temperature=0.0 (extraction) and
temperature=0.2 (narration) in your code, and why different values?**
> A: Temperature controls sampling randomness. Extraction needs
> determinism and faithfulness to the source text — 0.0 minimizes
> variation run-to-run. Narration is prose generation where a small amount
> of variation is harmless (and can read more natural) since it's
> constrained by the fixed findings it's summarizing.

---

## Machine learning (deeper / Phase 2-facing — know these are coming)

**Q: If you add an ML risk model later, what would the features be and
why not just use the rule engine's output directly?**
> A: Features would be *derived signals* the rule engine already computes
> or could compute — count of missing mandatory fields, number of
> contradictions (once the Consistency Agent exists), evidence confidence,
> note length, per-section completeness. The rule engine gives you a
> deterministic score; an ML model can learn a *non-linear, weighted*
> relationship between those signals and actual reviewer-labeled risk
> outcomes (from the feedback loop) — something fixed hand-picked weights
> (`0.4*C + 0.4*G + 0.2*E`) can't do. It's a way to validate/replace those
> provisional weights with data instead of assumption.

**Q: Why would you compare Logistic Regression, Random Forest, and
XGBoost specifically?**
> A: They represent increasing model capacity/interpretability trade-offs
> over the same tabular features: Logistic Regression is a linear,
> highly interpretable baseline (good for showing feature coefficients in
> a paper); Random Forest captures non-linear interactions with
> reasonable interpretability (feature importances); XGBoost typically
> gets the best raw performance on small-to-medium tabular data but is
> the least directly interpretable of the three. Reporting all three is
> standard practice for a tabular ML experiment section.

**Q: What's the difference between the rule-based risk thresholds you
have now and a trained ML classifier for risk?**
> A: The current thresholds (`risk_level_for` — 80/50 cutoffs) are fixed,
> hand-picked, and explicitly labeled provisional in the scoring note. A
> trained classifier would instead learn thresholds/boundaries from
> labeled outcomes (e.g., reviewer-confirmed high-risk cases), which is
> more defensible in a paper but requires a labeled dataset you don't have
> yet — which is exactly what the human-in-the-loop feedback DB is for.

---

## Evaluation / research methodology

**Q: How would you validate that your compliance score actually
correlates with real documentation quality?**
> A: You'd need expert-labeled ground truth — have clinical documentation
> reviewers score a sample of notes independently, then compute agreement
> (e.g., correlation, or precision/recall treating "missing X" findings as
> a binary classifier per section) between the system's findings and
> reviewer judgments. This is the same evaluation design the base paper
> used (comparing agent output to physician adjudication) and is the
> single most important experiment for the paper's credibility.

**Q: What is DeepEval / faithfulness evaluation, and why does it matter
here?**
> A: Faithfulness measures whether a generated finding/claim is actually
> supported by the retrieved evidence it cites, rather than hallucinated.
> Once the Evidence/RAG Agent exists, every finding will carry a
> `guideline_reference`; a faithfulness metric checks whether that
> reference genuinely supports the claim, which is a direct, measurable
> answer to "is this system hallucinating requirements."

**Q: Why is a JSONL flat file an acceptable choice for storage here, and
when would it stop being acceptable?**
> A: It's the simplest structure that supports the current need (append
> audit reports, load them all into pandas for the dashboard) with no
> concurrent-writer requirements and low volume. It would stop being
> acceptable once you need concurrent writes, partial queries without
> loading the whole file, or multi-user access — at which point you'd
> migrate to SQLite/Postgres, which only requires changing `storage.py`'s
> two functions because nothing else in the codebase touches the file
> directly.

---

## Evidence Agent / RAG

**Q: Explain what your Evidence Agent does and why it doesn't call an LLM.**
> A: For every compliance finding, it embeds the finding's text and
> compares it (via cosine similarity) against embeddings of every passage
> in a small guideline corpus (`data/guidelines/corpus.json`), returning
> the closest match plus a similarity score. It's pure retrieval — "which
> stored vector is closest" has one correct answer given fixed embeddings
> — so there's no judgment call to hand to an LLM, and no LLM-unreliability
> risk to introduce. The similarity score itself becomes `evidence_quality`
> (E) in the scoring formula.

**Q: Why did you hand-roll cosine similarity instead of using FAISS or a
vector database?**
> A: Scale. The guideline corpus has ~10 passages. A plain Python loop
> computing exact cosine similarity against all 10 is both correct and
> effectively instant — FAISS/Pinecone exist to make *approximate* search
> fast over millions of vectors, which is solving a problem I don't have.
> Adding a vector-DB dependency here would hide the actual mechanism
> (embeddings + cosine similarity) behind a library call, which is the
> wrong trade for a project whose point is understanding the system, not
> shipping it at scale. I'd revisit that choice once the corpus grows into
> the thousands of passages.

**Q: What does an embedding vector actually represent, and why does
cosine similarity make sense as a distance metric for text?**
> A: An embedding model maps text to a point in a high-dimensional space
> such that texts with similar meaning end up at points pointing in
> similar directions — trained via a self-supervised objective (roughly:
> text that appears in similar contexts should embed similarly). Cosine
> similarity measures the angle between two vectors' directions, ignoring
> their magnitude — which matters because embedding magnitude often
> reflects something incidental like text length, not meaning. Two vectors
> pointing the same way (angle near 0, cosine near 1) represent
> semantically similar text even if their raw magnitudes differ.

**Q: Your `evidence_quality` is the average similarity across all
findings. What does a low value actually tell you, and what could cause
it?**
> A: It's a proxy for "how well-grounded are the things this system is
> claiming." A low average means the rule engine flagged things the
> guideline corpus doesn't have a strong match for — which could mean the
> corpus is missing a relevant document (a corpus coverage gap), the rule's
> wording has drifted too far from how the guideline is phrased (an
> embedding/wording mismatch, not a real compliance gap), or, more
> concerning, that a finding is spurious. It's a diagnostic signal for the
> system's own reliability, not just a score component.

**Q: How would you evaluate whether your RAG retrieval is actually
correct, beyond eyeballing a few examples?**
> A: Build a small labeled set — for each finding type, the guideline
> passage a human reviewer agrees is the correct match — then measure
> retrieval accuracy (top-1 hit rate) and/or use a faithfulness metric
> (DeepEval, planned for Phase 3) checking whether the retrieved passage
> actually supports the claim being made. Right now I've only spot-checked
> retrieval manually while debugging (see the recommendation-text bug in
> the learning log) — that's enough to catch obvious problems during
> development but isn't a substitute for a real evaluation set before
> reporting results in the paper.

---

## Consistency Agent / Critic Agent (Phase 3)

**Q: You said this project's rule is "LLMs extract, never decide" — but
the Consistency Agent has the LLM find contradictions, which sounds like
a decision. Isn't that a contradiction (no pun intended)?**
> A: It's a deliberate, narrow exception, not an abandonment of the rule.
> The test is whether the task has a mechanical right answer given
> structured input. Compliance and evidence retrieval do (check a field;
> rank by similarity). "Do these two sentences describe the same patient
> state" doesn't — it's genuine language understanding with unbounded
> phrasings, which is what LLMs are for. I contained the risk three ways:
> forced exact quotes, code-level verification that the quotes actually
> appear in the note (`_is_grounded`, not just a prompt instruction), and
> capping the blast radius — its output only feeds a fixed, deterministic
> override table (the Critic Agent), never the score directly.

**Q: Why verify the quotes in code instead of just trusting the prompt
instruction to "use exact quotes"?**
> A: Because instructions are exactly what the base paper shows LLMs
> don't reliably follow under all conditions. A prompt instruction is a
> request; a substring check in `_is_grounded()` is a guarantee. If the
> model hallucinates a quote that isn't in the note, the check catches
> it and the finding is silently dropped before it ever reaches a report
> — the same "verify, don't just trust" principle behind `extra="forbid"`
> in the schemas.

**Q: Why does the Critic Agent use a fixed escalation table instead of
asking an LLM to weigh the Compliance and Consistency findings together?**
> A: That's almost exactly what the base paper's Reviewer + Double-Checker
> design did, and it's the source of the instability I'm arguing against.
> A fixed table (severity X contradiction -> floor risk at level Y) is
> deterministic and auditable: given the same score and findings, it
> always produces the same risk level, and every escalation can be traced
> to a specific rule and a specific finding. The trade-off is that it's
> less "smart" than letting a model weigh nuance — but for a compliance
> tool, reproducibility is worth more than a small amount of nuance.

**Q: Why can risk only be escalated, never de-escalated, by the critic?**
> A: Asymmetric risk: a contradiction is evidence something might be
> wrong, so it should be able to raise concern. But there's no symmetric
> case where a contradiction should make a note seem *more* trustworthy
> than its documentation completeness alone already implies — the
> deterministic rule engine already computed the best-supported "how
> complete is this note" answer, and nothing about finding a contradiction
> should ever argue for a rosier picture than that.

---

## LangGraph fan-out/fan-in and local-hardware reliability (Phase 3)

**Q: Walk through the LangGraph bug you hit with the fan-in join.**
> A: I wired `critic`'s two dependencies as two separate `add_edge()`
> calls (`add_edge("evidence", "critic")` and
> `add_edge("consistency", "critic")`), assuming that mirrored "critic
> needs both." LangGraph actually treats that as an OR — critic ran the
> instant *either* predecessor finished, which meant it sometimes ran
> right after `consistency` (which has no dependencies and finishes
> early) but before `compliance`/`evidence` had written their state keys
> — a `KeyError`. The fix is LangGraph's real join syntax: pass a *list*
> of source nodes to one `add_edge()` call,
> `graph.add_edge(["evidence", "consistency"], "critic")`, which is an AND.

**Q: Why didn't your test suite catch that bug?**
> A: Every existing test constructs state by hand and calls a function
> directly — they test each node's *logic* in isolation, never the
> graph's *scheduling*. This bug lived entirely in how nodes get
> scheduled relative to each other, which only exists once you run the
> actual compiled graph end-to-end. It's a concrete argument for why unit
> tests and full pipeline runs against real data are complementary, not
> redundant — they catch different classes of bugs.

**Q: You had three separate fixes for local model reliability. Why not
just one?**
> A: Because they were three different failure modes, not variations on
> one problem. (1) `ollama_guard()` — a lock — fixed *concurrent* requests
> exceeding VRAM together. (2) `OLLAMA_NUM_CTX` fixed a *single* request
> reserving more KV-cache memory than necessary, based on Ollama's
> default context window rather than what my prompts actually need. (3)
> `call_model()`'s retry wrapper fixed a transient runner crash that
> happened even with both of those in place, for reasons that didn't
> reproduce — a raw transport failure, not something either fix targeted.
> Diagnosing three overlapping-looking crashes as three separate causes,
> rather than assuming one fix should have solved everything, was the
> actual debugging work.

**Q: Are these three fixes relevant once you deploy against Gemini
instead of local Ollama?**
> A: Two of the three (the concurrency lock and the context-window cap)
> are specifically about a single consumer GPU's limited VRAM — a hosted
> API has no such constraint, so `ollama_guard()` becomes a no-op and
> `OLLAMA_NUM_CTX` stops mattering. The retry wrapper in `call_model()`
> stays useful regardless of provider, since transient network failures
> can happen against any HTTP API — it's just cheap insurance either way.
> That distinction matters for the paper: it separates what's a
> fundamental property of the architecture from what's an artifact of
> developing on constrained local hardware.

---

## LangSmith observability

**Q: How much code did adding LangSmith tracing actually require?**
> A: A handful of `@traceable` decorators on functions that already
> existed (`graph.py`'s node functions and `run_audit()`), plus three
> environment variables. No agent logic changed. That was possible
> because the pipeline was already structured as small functions with
> clear boundaries -- one function per agent -- so "add tracing" meant
> marking existing boundaries, not creating new ones. If tracing had
> required restructuring the code, that would have been a signal the
> original structure wasn't actually modular.

**Q: What does `@traceable` cost when tracing isn't enabled?**
> A: Nothing -- it's a no-op unless `LANGCHAIN_TRACING_V2=true` is set.
> That mattered specifically for this project given the local-hardware
> reliability investigation (§14 in the learning log): adding
> observability should never be what destabilizes an already
> resource-constrained setup.

**Q: Why wrap `run_audit()` in `@traceable` too, not just the individual
nodes?**
> A: Without a root span, each node would show up as a separate,
> disconnected trace. Decorating `run_audit()` makes it the parent span
> that every node nests under automatically (LangSmith infers nesting
> from call context), giving one trace per audited note instead of eight
> unrelated ones -- which is what makes "show me everything that happened
> auditing note X" possible.

---

## Human-in-the-loop (Phase 5)

**Q: How does the system decide which audits need human review?**
> A: `src/agents/triage.py:needs_review()` — a deterministic function
> synthesizing four signals every earlier agent already computed:
> `risk_level == HIGH`, a non-empty `critic_notes` (an escalation
> happened), any high-severity consistency finding, or the rule-based and
> ML-predicted risk levels disagreeing. It doesn't add new information —
> it's the same "keep the decision explainable" pattern as every other
> agent, applied to "should a human look at this" instead of "is this
> compliant."

**Q: Why is feedback stored per-finding instead of one rating per audit?**
> A: Because a single thumbs-up/down tells you THAT something was wrong,
> never WHAT. `FeedbackRecord` captures `target_type` +
> `target_description` + `original_value` + `verdict` (+
> `corrected_value`) for one specific thing — a risk level, a
> contradiction, a compliance finding. That granularity is what actually
> lets you later ask "is this specific rule's severity miscalibrated?" or
> "does this specific contradiction pattern keep getting flagged wrongly?"
> — questions a vague per-audit rating couldn't answer.

**Q: What's the actual plan for turning collected feedback into something
useful?**
> A: `src/ml/dataset.py`'s `generate()` is currently a synthetic-data
> generator (see Phase 4/§16) — once enough real `FeedbackRecord`s exist,
> it gets replaced by a function loading real `(features, reviewer_label)`
> pairs from `feedback_storage.load_all()`. Nothing downstream
> (`train.py`, `ml_risk_agent.py`) needs to change, because both are
> written against the `FEATURE_NAMES` contract in `src/ml/features.py`,
> not against the synthetic generator directly — that's a data-source
> swap, not new engineering.

**Q: Isn't it premature to build a human-in-the-loop system before you
have real users reviewing anything?**
> A: The mechanism and the data are separate claims, and I'm explicit
> about which one this is. `storage/feedback.jsonl` starts empty — I'm
> not claiming to have collected or analyzed real reviewer data, only
> that the infrastructure to do so exists and is exercised (the
> dashboard's Review Queue tab actually runs). Building the collection
> mechanism now means it's ready the moment real review starts, rather
> than being additional engineering work bottlenecking that transition
> later.

---

## DeepEval and the limits of LLM-as-judge

**Q: What happened when you ran your DeepEval "Consistency Validity"
metric against the known false positive from §15?**
> A: It failed to catch it -- the judge scored the false positive 0.8/PASS,
> judging it a valid contradiction, and its stated reasoning repeated the
> exact same misread as the original error ("rule out ACS" read as "ACS
> was ruled out"). As a control, I ran a genuinely valid contradiction
> through the same metric and it also scored 0.8/PASS -- correct, but
> identical to the false positive's score, so the metric gave no
> distinguishing signal between the two cases.

**Q: Why did that happen — is your DeepEval integration broken?**
> A: No, it's working as designed; the result itself is the finding. The
> judge model is the same local `llama3.2:3b` that made the original
> mistake, by design (`ProjectLLM` wraps whatever `get_llm()` returns, so
> evaluation runs on the same model the pipeline actually uses). Asking a
> model to grade its own class of systematic error isn't independent
> verification -- if a specific model consistently misreads "rule out X"
> as "X was ruled out," using that same model as judge doesn't surface
> that weakness, it can reproduce it. That's a known, general limitation
> of LLM-as-judge methodology, and this is a concrete, reproducible
> instance of it rather than a hypothetical concern.

**Q: So what's the fix?**
> A: Two candidates, not mutually exclusive: (1) use a genuinely
> different, ideally stronger model as judge than the one generating the
> output being judged -- an easy swap once `LLM_PROVIDER=gemini` is live,
> since the pipeline could run on one model and evaluation on another; (2)
> accept that this class of error needs a human reviewer, which is
> exactly the role of the Phase 7 human-in-the-loop feedback DB. I didn't
> implement either fix yet -- I reported the finding honestly and left it
> as a clearly stated next step, rather than quietly re-running until a
> different result looked better.

**Q: Doesn't reporting a negative result like this undermine your
evaluation section?**
> A: It strengthens it. A research paper claiming an evaluation harness
> that always works, with no negative results, is less credible than one
> that demonstrates the harness runs correctly, reports a real and
> specific limitation it surfaced, and explains exactly why that
> limitation exists mechanistically -- same-model-judging-same-model is a
> well-understood failure mode in the broader LLM-evaluation literature,
> and having a concrete example of it happening in this specific system is
> more valuable evidence than an untested assumption that evaluation
> "just works."

**Q: Why use GEval instead of DeepEval's built-in FaithfulnessMetric or
HallucinationMetric?**
> A: Those built-in metrics assume a generic RAG chatbot's input/output/
> retrieval-context shape, which doesn't cleanly match this project's
> data (a compliance finding + a retrieved guideline passage; two quoted
> statements + a contradiction claim). GEval lets you point an LLM judge
> at a plain-English rubric tailored to exactly what needs checking --
> including, for the Consistency Validity metric, explicitly naming the
> diagnostic-narrowing failure pattern this project has concrete evidence
> the model actually makes, which a generic metric wouldn't know to look
> for.

---

## A genuine (partially fixed) limitation: consistency false positives

**Q: Did the Consistency Agent actually work when you tested it on real
notes, or was it only validated with hand-crafted examples?**
> A: It worked in the sense of finding real, grounded quotes -- but I
> also found a genuine false positive: on a fully-documented note, it
> flagged "ACS is high on the differential" vs. "likely angina, rule out
> ACS" as a HIGH-severity contradiction, when that's actually normal
> diagnostic narrowing (the doctor is still actively investigating ACS
> while favoring angina). The model's own explanation showed it misread
> "rule out ACS" (ongoing action) as "ACS was ruled out" (a completed
> conclusion) -- a tense/aspect misunderstanding, not a fabrication.

**Q: Why didn't your quote-grounding check catch that?**
> A: Because grounding only verifies that cited text exists in the note
> -- it can't verify that the *relationship* claimed between two real
> quotes is correct. Those are different problems: fabrication (inventing
> text that isn't there) versus misinterpretation (misreading real text).
> I have a mitigation for the first (code-level substring verification);
> I don't have one for the second, because verifying that would require
> another judgment call, which just relocates the reliability problem
> instead of solving it.

**Q: What did you actually do about it, and why didn't you just keep
tuning the prompt until it looked fixed?**
> A: I added an explicit rule plus a negative few-shot example
> ("differential narrowing is not a contradiction") to the prompt.
> Re-testing: one of the two known false positives dropped from HIGH to
> LOW severity (a real, measurable improvement, since only medium/high
> severity contradictions escalate risk); the other persisted unchanged.
> I reported both outcomes rather than iterating until both examples
> looked clean -- fixing a prompt until it passes two known examples is
> overfitting to those two examples, not evidence of a general fix, and
> claiming "resolved" would be a stronger claim than the evidence
> supports.

**Q: Doesn't this undermine your whole argument against the base paper's
LLM-reliability problems?**
> A: The opposite -- it's the most direct point of comparison. The base
> paper found real unreliability in LLM clinical judgment (36.1%
> specificity, semantic-trigger sensitivity). This project doesn't claim
> to have solved that; it claims to have *contained the blast radius* of
> it, by (a) restricting LLM judgment to the one place it's genuinely
> needed, (b) verifying what can be verified (quote grounding), and
> (c) making sure the LLM's output only ever *escalates* a human-reviewable
> flag, never silently determines a final answer. This false positive is
> exactly the kind of thing containment #3 is for: a reviewer looking at
> `critic_notes` sees the two quotes immediately and can recognize the
> mistake in seconds. That's a fundamentally different (and more
> defensible) claim than "our LLM step is reliable."

---

## ML risk model (Phase 4)

**Q: Where did your training data come from, and why does that matter?**
> A: It's synthetic -- generated by `src/ml/dataset.py`, not real
> reviewer-labeled outcomes (which don't exist yet; that requires the
> human-in-the-loop feedback DB in Phase 5). I flag this explicitly
> everywhere it matters: every prediction the model makes carries a note
> saying it's trained on synthetic data. The point of building this now
> is to have the full ML pipeline (features -> train -> compare -> save ->
> predict) working and tested, so swapping in real labeled data later is
> a data-source change in one function, not new engineering.

**Q: If you just used your own scoring formula to label the synthetic
data, wouldn't the model just learn to reproduce that formula?**
> A: That's exactly the trap I avoided. If the label were generated by
> running the same deterministic formula that also produced the features,
> the model would trivially learn to re-derive it and score ~100% --
> which would prove the model can memorize arithmetic, nothing else.
> Instead, the synthetic label uses a DIFFERENT set of weights than
> `compliance_score_from()`/`critic_agent.decide()`, plus injected
> Gaussian noise standing in for reviewer subjectivity. That's why macro
> F1 lands around 0.79-0.83 instead of 1.0 -- there's real, irreducible
> noise in the label the model can't perfectly resolve, which is a much
> more honest stand-in for real human-labeling disagreement than a clean,
> trivial target would be.

**Q: Why compare three models instead of just picking the best one and
moving on?**
> A: Because the comparison itself is the result worth reporting. On this
> dataset, Random Forest won on macro F1 (0.829) despite Logistic
> Regression having slightly higher raw accuracy (0.857) -- that's a
> concrete example of why accuracy alone can mislead: it can be dominated
> by whichever class is most common, while macro F1 punishes a model
> that's weak on a rare-but-important class (here, likely HIGH risk,
> which matters most to get right). Reporting only one model's number
> would hide that trade-off.

**Q: Why is the ML prediction kept separate from the final risk_level
instead of replacing the rule-based decision?**
> A: Two reasons. First, methodologically: swapping in the "smarter-
> looking" model as ground truth would hide disagreements between the two
> approaches instead of surfacing them -- and the agreement/disagreement
> rate between rule-based and ML-based risk assessment is itself a
> reportable experimental result. Second, practically: the ML model is
> trained on synthetic data right now, so treating its output as
> authoritative would be building the system's actual decisions on a
> foundation I've explicitly said isn't validated yet. It becomes a
> candidate for a bigger role only once it's retrained on real feedback
> data and evaluated against real outcomes.

---

## From a real bug: silent vs. loud failure

**Q: You found a real bug where extraction silently returned an empty
note instead of erroring. Walk through what happened and how you fixed
it.**
> A: On a repair retry, the 3B local model got confused and echoed back
> the JSON *schema definition* (keys like `$defs`, `properties`) instead
> of a data instance. Because every field in `ExtractedNote` is optional,
> Pydantic validated that schema-shaped junk as a technically-valid but
> completely empty note — silently, with no error. I fixed it two ways:
> `ConfigDict(extra="forbid")` so unrecognized top-level keys raise a
> validation error instead of being dropped (turning silent corruption
> into a loud, retryable failure), and a few-shot example in the prompt
> to reduce how often the confusion happens in the first place. See
> `docs/LEARNING_LOG.md` §8 for the full trace.

**Q: Why is "valid JSON that matches your schema" not sufficient
evidence that extraction worked correctly?**
> A: Schema validation only checks *shape*, not *provenance* — it can't
> tell the difference between "this note really has nothing documented"
> and "the model failed and returned junk that happens to satisfy an
> all-optional schema." Any schema where most/all fields are optional is
> structurally exposed to this ambiguity. `extra="forbid"` closes one
> specific version of the gap (rejecting unexpected keys), but the
> broader lesson is that schema validation is necessary, not sufficient,
> for correctness — which is exactly why an Evidence/consistency layer on
> top of raw extraction (Phase 2) matters, not just a parser.

**Q: You found a second bug — a formatting fallback that silently used
the wrong string — after the Evidence Agent was already built. Walk
through it.**
> A: `rules_engine.py` generated a finding's display text with
> `recommendation.format(field=field) if "{field}" in recommendation else field`
> — the `else` branch was meant to fall back to the full recommendation
> sentence, but I'd written `field` (the raw attribute name, e.g.
> `"medical_history"`) instead of `rule["recommendation"]`. It affected 7
> of 8 rules and passed every existing test, because the tests checked
> section names and scores, never the exact wording of a finding. It only
> became visible as *degraded output quality*: an unhelpful string in the
> dashboard, and — more interestingly — measurably worse RAG retrieval for
> the affected findings, since a bare field name embeds less precisely
> than a full sentence. Fixed by using `rule["recommendation"]` in the
> fallback branch.

**Q: What does that bug tell you about the limits of unit testing for a
pipeline like this?**
> A: Unit tests verify what you thought to assert — mine checked that the
> right *section* was flagged and that *scores* were numerically correct,
> which this bug didn't break. It broke the *content* of a string field
> nobody had written an assertion against, and its real-world impact only
> showed up several steps downstream, in a different agent's output
> quality. The lesson: unit tests catch regressions in what you specified;
> they don't catch a gap in what you specified. Actually running the full
> pipeline against real inputs and reading the output — not just checking
> that it doesn't crash — is a necessary complement, not a nice-to-have.

**Q: Why did adding a rule ("most list fields are flat strings") cause a
*new* failure (the model put `symptoms` as strings too), and what does
that tell you about prompting small models?**
> A: The model over-generalized a just-given instruction beyond its
> intended scope — a known failure mode where recent/salient instructions
> get applied more broadly than intended, especially in smaller models
> with weaker instruction-following. It's a reminder that adding a rule to
> fix one failure can introduce another, so every prompt change needs to
> be re-validated against the full test set, not just the case that
> motivated it (which is exactly what re-running `scripts/seed_dashboard.py`
> against all 5 sample notes after each prompt edit caught here).

---

## "Why not just—" questions (common interviewer pushback)

**Q: Why not just use LangChain's `with_structured_output()` / tool
calling for extraction instead of hand-rolling JSON parsing + retry?**
> A: `with_structured_output` relies on the model's function/tool-calling
> support, which is inconsistent on small local models (`llama3.2:3b`)
> and adds a layer of library "magic" that's harder to debug when it goes
> wrong. Hand-rolling the parse+repair loop is more code but fully
> transparent — you can see exactly what was sent, what came back, and
> why a retry triggered, which matters both for debugging on a 3B model
> and for being able to explain the mechanism precisely in a paper. It's
> also provider-agnostic in the exact same way `config.py` already is —
> switching to Gemini doesn't risk hitting a structured-output feature gap.

**Q: Why not have the Compliance Agent be one LLM call with the rules
listed in the prompt, instead of a separate rules engine module?**
> A: Because that reintroduces the exact instability this project is
> designed to avoid — an LLM interpreting rules against text is still
> judgment, not computation, and reintroduces prompt/semantic sensitivity.
> Encoding rules as data (`documentation_rules.json`) plus a small
> deterministic interpreter (`rules_engine.py`) makes the rule set
> auditable (a compliance officer can read the JSON), versionable, and
> testable independent of any model.

---

## Swapping in real data (Phase 5, §20)

**Q: Why keep `documentation_rules.json` synthetic but replace
`corpus.json` with real CMS PDF text — isn't that inconsistent?**
> A: They answer different questions. `documentation_rules.json` is this
> project's own institutional *policy* — what it has decided to check and
> how heavily to weight each check — and policy is legitimately something
> a project author defines, synthetic or not. `corpus.json` is *evidence*
> that policy is grounded in something real — it's the thing the Evidence
> Agent retrieves to show "here's the actual guideline text supporting
> this finding." Evidence that's fabricated (even plausible-sounding
> fabricated evidence) undermines the entire Evidence Agent's purpose in a
> way that an author-authored policy weight doesn't.

**Q: You found a real CMS passage that says "rule out" is standard
diagnostic phrasing. Doesn't that just retroactively justify the §15
false positive instead of fixing it?**
> A: No — it sharpens exactly what the bug is. The Consistency Agent
> wasn't wrong about *what the rule requires* (nothing here claims CMS's
> standard is different from what the model thinks); it was wrong about
> *reading English tense* — treating "rule out ACS" (present, ongoing) as
> "ACS was ruled out" (past, completed). The CMS quote doesn't fix that
> misreading, it gives an authoritative, citable source for *why* that
> misreading matters: it's not this project's opinion that "rule out"
> phrasing is fine, it's the actual documentation standard the system is
> auditing against.

**Q: You found 5,000 real notes in mtsamples.csv but only used 45 — and
by your own admission, some of those 45 aren't even full encounter notes.
Why not filter harder, or use more?**
> A: Two separate tradeoffs. Volume: this pipeline makes several LLM
> calls per note on a resource-constrained local model (§14) — 45 was
> chosen as enough for real specialty/quality variance in the analytics
> dashboard without an multi-hour seeding run being the norm during
> development. Filtering: specialty label is a cheap, honest proxy for
> "this is an encounter note," not a perfect one — catching the dobutamine
> stress echo / exam-template cases would need actual content
> classification (e.g. checking for HPI-like language), which is a
> real filtering improvement worth doing later, not something to silently
> claim was already done. Reporting the imperfect filter's actual output
> honestly is more defensible than a filter that looks clean because its
> failure cases were never checked.

---

## Document ingestion (Phase 5+, §21)

**Q: Why not just OCR everything, including handwriting, and let the
Extraction Agent sort out what's usable?**
> A: Because a confidently-wrong extraction is worse than no extraction.
> Free-form clinical handwriting OCR is unreliable even in commercial
> tools — feeding garbled OCR text into a pipeline that then produces a
> normal-looking compliance score and risk level would make a low-quality
> input look exactly as trustworthy as a clean one. Scoping to typed/
> printed documents only, and surfacing `ocr_used` in the report, means
> the system is honest about when it's less sure of its own input, rather
> than hiding that uncertainty behind a report that looks the same either way.

**Q: You found the extraction model hallucinating "symptoms" from a sales
report. Doesn't that undermine the whole project's premise?**
> A: No — it's exactly the kind of failure this project's design is built
> to contain, not eliminate. `is_extraction_empty()` alone couldn't catch
> it, because the model returned data, not emptiness. The actual defense
> is architectural: nothing downstream trusts that data blindly — Evidence
> Agent grounds every finding in a retrieved passage, Consistency Agent's
> quotes are checked against the raw text, and now (§21) there's an
> explicit prompt guard plus a deterministic emptiness check as a second
> layer. Finding this failure by actually testing an edge case, then
> reporting it honestly rather than only testing inputs expected to work,
> is itself evidence the project's own honesty standard is being applied
> to itself, not just to the base paper's methodology.

---

## Rule engine v2 — 258 rules, 52 automated (Phase 6, §22)

**Q: You had a 258-rule CSV. Why only automate 52 of them instead of
finding a way to check all of them?**
> A: Because most of the other 206 need data this project doesn't have,
> and faking a check against data you don't have is worse than admitting
> the gap. Concretely, three real blockers: (1) most ICD-10 rules need an
> ASSIGNED billing code to cross-reference — this project extracts
> diagnosis text, it doesn't assign codes; (2) E/M-level and per-organ
> exam-level rules need to know which billing complexity level is being
> CLAIMED for the encounter, which isn't in free-text notes and was never
> in scope; (3) documentation-integrity rules (signature timing,
> copy-paste detection) need EHR audit-trail metadata, and this system's
> only input is note text. `rules_engine.NOT_AUTOMATABLE_REASONS`
> documents exactly which category each unautomated rule falls into,
> rather than silently dropping them.

**Q: How does a rule like `CHEST-002` (\"chest pain assessment must
document cardiac risk factors\") know when to apply?**
> A: A deterministic keyword match against already-extracted structured
> fields (`_condition_applies()` in rules_engine.py) — if "chest pain" or
> similar appears in the chief complaint, diagnoses, or symptom names,
> the CHEST-* bundle applies for that note. It's not a new LLM judgment
> call (it's a plain substring check over data the Extraction Agent
> already produced), but it IS a heuristic — a note where diabetes is
> only mentioned as someone else's risk factor would still trigger the
> DIAB-* bundle. Documented as an approximation, not claimed to be exact.

**Q: Why did documentation_completeness's formula change when you added
more rules — doesn't a weighted average with more terms just average out
differently?**
> A: The AVERAGE stayed a weighted average; what changed is which terms
> get included per note. Condition-gated rules that don't apply to a
> given note (e.g. HTN-003 on a note with no hypertension) are excluded
> from BOTH the numerator and denominator — not scored as a failure, not
> ignored either, genuinely treated as "not applicable here." A note
> satisfying every rule that DID apply to it still scores exactly 1.0, no
> matter whether that turned out to be 20 rules or 45.

**Q: Retraining the ML model after this rule-set change hit two separate
crashes. What happened, and what does it teach about the ML component's
design?**
> A: First, a raw sklearn error — the saved model was trained on the OLD
> 8-section feature schema, and even after fixing the code and retraining,
> the ALREADY-RUNNING API process kept using its in-memory cached copy of
> the old model until restarted (same "load-once, cache in memory"
> pattern as the guideline corpus in §20 — worth remembering any time a
> file that's loaded once and cached changes shape). Second, after fixing
> that, the newly retrained model's label distribution had collapsed to
> 99.5% one class — investigating showed the synthetic label formula's
> per-finding penalty coefficients were calibrated for ~5 findings per
> note and were never rescaled for the new rule set's typical ~15-25
> findings per note. Both were found by actually running the pipeline
> and checking real output, not assumed to work because the code compiled
> — the same "verify, don't assume" standard as the ACS fix in §15 and the
> extraction-hallucination fix in §21.

**Q: `scripts/slo_scorecard.py` reported 100% of real audits get flagged
for human review, against a stated <20% target. Is that a bug?**
> A: Not a code bug — a real, informative finding about calibration. The
> triage/threshold logic (risk_level_for's 80/50 cutoffs, critic
> escalation floors) was never validated against THIS rule set's typical
> score distribution; it was tuned, informally, against the old 8-rule
> one. A rule set that checks 52 things instead of 8 will legitimately
> produce lower completeness scores on the same notes, which pushes more
> notes into HIGH risk under thresholds that were never recalibrated for
> that shift. The honest fix isn't code — it's real reviewer feedback
> telling you whether these notes actually deserve HIGH, or whether the
> thresholds need to move. Reporting the 100% number rather than tuning
> thresholds ad hoc until it looks better is the same choice made
> throughout this project: report the number, then explain what it is
> and isn't evidence of.

---

## Rule set v3 — 46 rules, 46 automated (Phase 7, §23)

**Q: Why not just keep the 258-rule file and slowly automate more of it
over time?**
> A: Because a 258-row file where 80% of the rows silently do nothing is
> worse documentation than a 46-row file where every row works —
> especially for a compliance system, where a reader (a grader, a
> teammate, a future auditor of the auditor) reasonably assumes a listed
> rule is being checked. Keeping the full file as a reference/citation
> library (it still exists, `compliance_rules_full.csv`) while making the
> ACTIVE file 100% functional is more honest than either deleting the
> research entirely or leaving it mixed in with what's actually live.

**Q: How did you decide which 7 new rules to add, instead of just picking
CMS rules you'd already used?**
> A: Deliberately looked at OTHER real documentation-quality sources this
> project hadn't cited yet — Joint Commission standards (discharge
> summary elements, pain reassessment, patient education verification,
> medication reconciliation, the Do Not Use abbreviation list), the AMA
> Code of Medical Ethics (informed consent), and CMS telehealth guidance.
> Each was screened against the same bar Phase 6 used for automatability:
> can this be checked from note text alone, using a field the Extraction
> Agent can realistically populate? Rules that failed that bar (most
> ICD-10 sequencing rules, billing-level rules) were left out, same
> reasoning as before, just applied to NEW candidates instead of the old
> 258.

**Q: The `DQ-DONOTUSE-001` abbreviation check can misfire on "MS" for
Multiple Sclerosis. Why ship a rule with a known false-positive case
instead of fixing it first?**
> A: Because the alternative — silently dropping "MS" from the banned
> list to avoid the collision — would hide a REAL Joint Commission
> requirement to dodge a rare, flagged edge case, and pretending the
> check has no failure mode would be worse than shipping it with the
> failure mode documented. The same judgment call is made throughout this
> project (the CHEST-*/DIAB-*/HTN-* keyword gates have the identical
> "can misfire" caveat) — a documented heuristic that's honest about its
> blind spot is more trustworthy than a slightly-narrower one presented
> as exact.

**Q: `DQ-DONOTUSE-001` needed you to change `evaluate()`'s function
signature. Why didn't the other 45 rules need that?**
> A: Because every other rule checks the STRUCTURED extraction
> (`ExtractedNote`), which `evaluate()` already received. Checking for a
> banned abbreviation is fundamentally different — it's a question about
> the note's literal wording, and structured extraction deliberately
> throws literal wording away (that's the whole point of extracting
> "chief_complaint": 'chest pain' instead of keeping the original
> sentence). The only way to check something about exact text is to give
> the function the text — hence `raw_note` as a new, OPTIONAL parameter,
> so callers that never have raw text (unit tests, the synthetic ML
> dataset generator) don't break; that one rule is just skipped for them.

**Q: `corpus.json` changed on disk — why did you have to restart the
API server for that to matter?**
> A: `embeddings.py`'s `GuidelineCorpus` embeds the corpus exactly once
> per process and caches the vectors in memory (`_ensure_embedded`) —
> deliberate, since re-embedding ~10 passages on every request would be
> pure wasted latency for data that essentially never changes at runtime.
> The cost of that caching choice is that it's a load-once file, not a
> live-reloaded one: a running process keeps using whatever corpus it
> embedded at startup until it's restarted. This is the same category of
> thing as `models/risk_model.joblib` — a file on disk that a long-running
> process reads once and then trusts, not something to expect hot-reloads
> from without adding that machinery deliberately.

---

## Fixing (and failing to fix) two extraction bugs (§24)

**Q: Your fix for the `discharge_condition` miss was "add a second
few-shot example." Why would that work when the field was already
described in the prompt's text instructions?**
> A: Because the single existing example only ever showed
> `discharge_condition` (and three other §23 fields) as `null` — the
> model had literally never been shown what "fill this in" looks like
> for those fields, only ever "leave it null." A text rule describing a
> field and a worked example demonstrating it are different kinds of
> signal to a small model; adding a second example that fills in exactly
> the fields the first one always left empty gives it a positive
> instance to pattern-match against, which a written rule alone doesn't.

**Q: You built `_coerce_to_schema_shape()` to fix malformed model output
instead of just improving the prompt further. The prompt already had an
explicit rule against wrapping strings in objects — why add code instead
of a stronger rule?**
> A: Because the explicit rule already existed (§22: "Never use objects
> like `{"name": ..., "value": ...}`") and the model violated it anyway,
> under its own repair-retry, twice, on the same run. That's direct
> evidence re-wording the instruction wasn't going to fix it. This
> project's whole thesis (§0) is not to trust an LLM with a job it keeps
> demonstrably failing at — that applies to output *formatting*
> reliability exactly as much as it applies to compliance *judgment*.
> Writing deterministic code that repairs the two shapes actually
> observed is cheaper (no extra 150-200s LLM round-trip), more reliable,
> and directly testable (`tests/test_llm_json.py`), where "try rewording
> the prompt again" is none of those things.

**Q: Why is `_coerce_to_schema_shape()` written generically against
`model_cls.model_fields` instead of just special-casing the specific
`ExtractedNote` fields you saw fail?**
> A: Two reasons. First, `llm_json.py`'s whole existing design is one
> shared helper for every agent needing structured output (extraction
> today, consistency-checking too) — a fix hardcoded to `ExtractedNote`
> would silently not protect `ConsistencyFinding`, which is exactly the
> kind of place-specific patch this project has repeatedly found and
> fixed elsewhere (e.g. `FEATURE_NAMES` breaking when the rule set grew,
> §22). Second, `ExtractedNote` has grown three times already (8 → 26 →
> 32 fields) — a hardcoded field list is a maintenance liability that
> silently stops covering new fields, where introspecting
> `model_fields` covers them automatically.

**Q: You tried to fix `return_precautions` hallucinating text from a
few-shot example, and it still hallucinated after two different prompt
changes. Why report that as a finding instead of just continuing to
iterate on the prompt until it worked?**
> A: Because the second attempt is what makes this a real result instead
> of an inconclusive one. The first fix (removing the leaking example's
> literal phrase) plausibly could have just needed better wording. The
> second attempt used maximally explicit wording — naming the exact
> leaking phrase and forbidding it outright — and got byte-for-byte the
> same hallucinated output. Two independent, differently-shaped attempts
> failing identically is real evidence about the failure's nature (a
> content-completion habit, not a wording gap), which is more valuable
> for a paper's discussion section, honestly reported, than a quietly
> abandoned third attempt would have been. It's the same discipline as
> §15's ACS false positive and §18's DeepEval same-model-judge miss:
> report what a real experiment showed, don't keep re-running it hoping
> for a different answer.

**Q: If prompting can't fix the `return_precautions` hallucination, what
would?**
> A: A deterministic grounding check, applied after extraction instead
> of during it: check whether the extracted field's key words actually
> appear in the raw note, and null the field out if they don't. This is
> the same "don't trust the LLM's judgment, verify with code" principle
> as `rules_engine.py`, and structurally the same idea as the Evidence
> Agent's cosine-similarity retrieval — except grounding an *extraction*
> against its source note, instead of grounding a *finding* against a
> guideline corpus. Not built yet (see LEARNING_LOG's roadmap item 11) —
> it's a real design decision (which fields, what overlap threshold,
> whether to silently null or flag/log a dropped field) that deserves
> its own verified pass, not a rushed addition under time pressure.

**Q: Why did you accept a fix verified on exactly one real note, rather
than running it against more of the 45 real notes before calling it
done?**
> A: Partly local-hardware cost (each real extraction call takes
> 150-200s+ on this project's dev machine, see §14) and partly
> consistency with how every other fix in this project has been handled
> (§21's hallucination mitigation, §23's end-to-end verification) — one
> real, honestly-reported round-trip, not zero, but also not pretending
> that's the same as proof at scale. That's explicitly why LEARNING_LOG's
> roadmap keeps "reseed all 45 real notes" (item 14) open and now frames
> it as the real test of §24's fixes too, instead of letting a
> single-note pass quietly stand in for full validation.

---

## Building the grounding check (§25)

**Q: Your grounding check is "at least half the significant words must
appear in the raw note." Why not use embeddings/cosine similarity, the
way the Evidence Agent already does for guideline grounding elsewhere in
this codebase?**
> A: Deliberate simplicity, the same call made for the RAG corpus's
> hand-rolled cosine similarity over a 10-item corpus instead of pulling
> in FAISS. Embedding similarity is the right tool when you're ranking
> semantically-similar-but-differently-worded passages against each
> other (the Evidence Agent's actual job). Here the failure mode observed
> was much cruder — literal fabricated vocabulary ("redness," "drainage")
> that never appeared anywhere in the note at all — so a literal word-
> presence check catches the actual problem directly, is instantly
> explainable to a reviewer, needs no extra model call, and is trivially
> unit-testable. Reaching for embeddings here would be solving a problem
> this project doesn't actually have yet.

**Q: You applied the grounding check to 9 specific fields, not every
field on `ExtractedNote`. How did you decide which fields, and isn't
that arbitrary?**
> A: It's scoped to the fields that PARAPHRASE the note in the model's
> own words (`return_precautions`, `discharge_condition`,
> `clinical_reasoning`, `chronic_condition_status`, `informed_consent`,
> `pain_reassessment`, `patient_understanding_verified`,
> `encounter_modality`, `telehealth_consent_location`) — deliberately
> excluding fields like `medications` or `vitals`, which the prompt
> instructs to be copied close to verbatim from the note. A word-overlap
> check makes sense against a field that's supposed to be a summary of
> something explicitly stated; it would be close to meaningless against
> a field that's already supposed to quote the note directly. It's an
> honest, acknowledged limitation (LEARNING_LOG roadmap item 12) that
> this line was drawn by judgment, not measurement, and that
> `chief_complaint` — arguably also a paraphrase — isn't included yet.

**Q: While verifying this fix, you found the model returning the exact
same `return_precautions` phrase on THREE completely unrelated notes —
a COPD discharge, a few-shot example, and a pediatric asthma admission.
Doesn't that mean your grounding check is a band-aid over a much worse
underlying problem?**
> A: Yes, and that's said directly in §25, not glossed over. The
> grounding check doesn't fix WHY the model does this (it looks like the
> model anchored onto the second few-shot example's literal wording as a
> template answer, rather than reasoning about each specific note) — it
> only guarantees that whatever the model outputs for these fields either
> traces back to the actual note or gets nulled. That's the right scope
> for a symbolic guard rail: it doesn't need to explain or cure the LLM's
> behavior, only bound the damage it can do to the final report. The
> actual root-cause question — does removing concrete example wording
> from the few-shot examples entirely reduce this copying behavior? — is
> called out explicitly as untested, in LEARNING_LOG roadmap item 11, not
> assumed solved because the symptom is now contained.

**Q: How do you know your fix works, versus just moving the failure
somewhere your test happened not to look?**
> A: Three independent real LLM round-trips against three different real
> notes, not one — the COPD note (twice, once bare and once with the
> check active), and a second, unrelated pediatric asthma note chosen
> specifically because it contains its own genuine return-precaution-
> shaped sentence ("go to the ER if he got worse"), to check the false-
> positive direction too (does the check wrongly null a real extraction?
> it didn't get the chance to, because the model didn't extract that
> sentence at all — itself a data point, reported honestly rather than
> claimed as a clean true-positive test). Combined with `discharge_condition`
> being correctly kept, un-dropped, on every single run in this section,
> that's real (if limited-scale) evidence for both directions the check
> needs to get right — not just the direction that happened to be the
> original bug report.

---

## The full 45-note reseed (§26)

**Q: You archived the old audit data instead of deleting it before
reseeding. Why does that matter?**
> A: The old 29 entries were scored under a rule set from two versions
> ago (`§22`'s 8-field-era schema — no `discharge_condition` field even
> existed yet) mixed with at least one ad-hoc test entry
> (`phase7_test`). Mixing that into a "fresh" v3 reseed would have
> silently corrupted the Analytics tab with incomparable data — the same
> lesson `_ollama_lock`/model-caching bugs elsewhere in this project keep
> teaching: stale state left lying around causes confusing failures
> later. Archiving instead of deleting follows this project's own
> general rule about not discarding state without understanding it
> first — it cost nothing to keep, and it's a legitimate provenance
> record of what the system used to say before this pass.

**Q: The reseed found a note (`note_43`) that failed extraction
completely, and it wasn't caught by the coercion layer you built in
§24. Doesn't that mean §24 was insufficiently tested before being
called done?**
> A: It means §24 was tested against the one failure mode it had
> actually seen, honestly labeled as verified on one note, not proven
> at scale — see LEARNING_LOG's own roadmap item 14 explicitly flagging
> this as open before the reseed ran. This is close to the ideal outcome
> for that kind of honest scoping: the reseed was specifically run to
> find exactly this kind of gap, and it did, on the very first attempt.
> A coercion layer that already covered every possible malformation
> before ever seeing one wouldn't be evidence of good engineering, it
> would be evidence of not actually testing against reality — the same
> philosophy behind writing `tests/test_llm_json.py`'s fixtures from
> real failures instead of imagined ones.

**Q: Explain the numbers: 13 of 44 notes had a field dropped by the
grounding check, but `note_33` alone accounted for 5 of those drops.
Why does that specific note matter more than the raw percentage
suggests?**
> A: Because it's evidence about WHEN the failure happens, not just how
> often. Every other drop was one field on one note. `note_33` (a
> psychiatric consult for attempted suicide) is about as far from either
> few-shot example's content (a diabetes follow-up, a suture removal) as
> any note in this corpus — and on exactly that note, the model didn't
> produce one plausible-sounding guess, it reproduced content from BOTH
> examples across five different fields at once. That's consistent with
> a specific mechanism (falling back to memorized template content under
> maximum distribution shift), not just generic noise, and it's the kind
> of concrete anecdote a paper's discussion section can actually explain,
> not just a percentage to report.

**Q: You ran an experiment to test whether removing wording from the
few-shot examples fixes the hallucination, and it "worked" for the field
you edited but broke a different set of fields on the same test. Was
this experiment a failure?**
> A: No — it's exactly the useful outcome an honest experiment can
> produce, even though it isn't the fix everyone would have preferred.
> Before this: two prompt interventions had failed to stop
> `return_precautions` specifically. This experiment answers a sharper
> question — is the problem THIS FIELD'S wording, or something more
> general about the model's behavior under distribution shift — and gets
> a clear answer: general. That's more useful to know than "the fix
> didn't work," because it tells you where NOT to keep spending effort
> (further per-field prompt tweaks) and validates where effort already
> went (the grounding check, which caught the new failures too, on the
> very same run). A negative result that narrows the hypothesis space is
> not a wasted experiment.

**Q: After four failed prompt-level attempts, why not just remove the
few-shot examples entirely instead of maintaining the grounding check as
a permanent guard rail?**
> A: Because the two things fix different, independent problems.
> Removing the examples would plausibly bring back §23's original bug —
> `discharge_condition` (and similar fields) coming back null even when
> explicitly stated, because the model would never have seen a positive
> instance of any of these fields being filled in. The grounding check
> doesn't have that tradeoff: it only removes a value that ISN'T
> supported by the note, so keeping richer few-shot examples (which help
> genuine recall) while also keeping the grounding check (which catches
> what those same examples cause the model to over-generate) plays to
> each mechanism's strength instead of trading one failure mode for the
> other.

---

## A real 500 from the live dashboard (§27)

**Q: A user got "Internal Server Error" through your dashboard. Your
first move was to re-run the exact same note directly through
`run_audit()`, bypassing the API and UI entirely. Why start there instead
of reading the code for bugs?**
> A: Because a generic 500 could mean two very different things — a
> reproducible bug in the pipeline's logic, or a one-off environmental
> hiccup (this project's local Ollama setup has documented connection
> flakiness since §14) — and those need completely different fixes.
> Reproducing first, with the EXACT input, is what tells you which one
> you're dealing with before you spend time on the wrong one. It came
> back clean, which was itself useful evidence: the note's content wasn't
> the cause, which pointed straight at a transient failure instead of a
> logic bug.

**Q: If your reproduction succeeded, what was actually left to fix?**
> A: The reproduction answered "is this input broken" (no), not "is the
> system's error HANDLING correct" (it wasn't). Reading `extract_node`/
> `consistency_node` with that question in mind found a real gap: both
> only caught `StructuredOutputError` — the LLM producing bad JSON — not
> the LLM call failing outright (a connection reset, a crashed runner),
> which is a documented, different, real failure mode on this exact local
> setup. That gap exists and is provably wrong regardless of whether it's
> what actually happened in the user's specific request — a raw
> `ConnectionError` from `llm.invoke()` unquestionably was not being
> caught by an `except StructuredOutputError` clause, by definition.

**Q: You said you couldn't confirm the original root cause. Isn't
shipping a fix without confirming the root cause just guessing?**
> A: No — it's fixing a real, demonstrated defect (too-narrow exception
> handling) that's independently worth fixing whether or not it's what
> caused this specific incident. The honest framing in LEARNING_LOG says
> exactly this: the fix closes a real gap, it doesn't claim to have
> proven what caused the one event that surfaced it. That distinction
> matters — claiming root-cause certainty you don't have would be a
> worse mistake than fixing a real bug and saying plainly that its
> connection to this one incident is a strong hypothesis, not a
> confirmed fact.

**Q: Both `extract_node` and `consistency_node` got the same fix
(catch `Exception`, not just `StructuredOutputError`), but they handle
the failure differently — one is fatal, one degrades gracefully. Why the
same exception-handling fix for two different behaviors?**
> A: Because the fix is orthogonal to the behavior. Each node already had
> the RIGHT response designed in for its own role in the pipeline —
> extraction failing is fatal because nothing downstream has data to work
> with; consistency failing is recoverable because it's a supplementary
> check. The bug was never which behavior each node chose, it was that
> both nodes' `except` clause was narrower than the real set of ways an
> LLM call can fail. Widening both to `Exception` just means every real
> failure now reaches the correct, already-existing behavior for that
> node, instead of only the one specific failure type (`StructuredOutputError`)
> this project had happened to test against first.
