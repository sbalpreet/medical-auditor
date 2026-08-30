# Medical Record Auditor (Agentic AI)

An AI system that reads a clinical note and checks: **is this documented well enough?**

It doesn't diagnose patients. It checks whether the *paperwork* is complete — is the symptom description detailed enough, is a treatment plan written down, is there a follow-up plan, was informed consent documented, does anything in the note contradict itself, and so on — against 46 real documentation rules sourced from CMS E/M guidelines, Joint Commission standards, and the AMA Code of Medical Ethics. **Every one of those 46 rules is actually checked** — not a padded list of things it claims to look for; see [`docs/LEARNING_LOG.md` §23](docs/LEARNING_LOG.md) for exactly how that was verified. Then it tells you exactly what's missing, points to the real rule it's based on, and flags anything that needs a human to double check.

This is a research/course project comparing itself against a published paper ("Using secure AI agents integrated within the EMR for the evaluation of blood culture appropriateness") that found plain LLM judgment unreliable for this kind of task. This project's whole design bet is: **let AI read the note, but let plain code make every decision** — that's the thing being tested.

## What it looks like

**Run a note through the auditor** (paste text, or upload a PDF/photo/Word doc):

![Run Audit tab](docs/screenshots/01_run_audit_tab.png)

**See stats across every note audited so far:**

![Analytics tab](docs/screenshots/02_analytics_tab.png)

**Review flagged cases and tell the system if it got it right:**

![Review Queue tab](docs/screenshots/03_review_queue_tab.png)

## How it works, in plain steps

You give it a clinical note (text, PDF, photo, or Word doc). It goes through 8 steps automatically:

1. **Reading** — an AI reads the messy note and turns it into a neat, organized checklist (symptoms, history, medications, diagnosis, plan, etc.)
2. **Grading the checklist** — plain code (no AI) compares that checklist against 46 real documentation rules — all of them actually checked, none of them padding — and lists what's missing
3. **Proof-finding** — for everything flagged as missing, it finds and quotes the exact real guideline sentence that explains why it matters
4. **Fact-checking** — a second AI re-reads the whole note looking for contradictions (like one part saying "no chest pain" and another treating chest pain)
5. **Final call** — plain code combines the checklist score and any contradictions into one risk level: LOW / MEDIUM / HIGH
6. **Second opinion** — a separately trained model makes its own independent guess at the risk level, just so the two can be compared
7. **Report** — everything gets bundled into one report: score, what's missing, proof, contradictions, plain-English summary
8. **Human check** — if anything looks risky, or the two risk guesses disagree, it gets flagged for a person to review

A person can then confirm or correct any flagged audit in the Review Queue tab — that feedback is what will eventually let the "second opinion" model learn from real judgment instead of made-up practice data.

## Is this ready to trust in production?

No — and that's intentional, this is a research project, not a shipped product. Concretely, right now:
- All 46 active rules are automated, but rules that need data this project doesn't have (assigned billing codes, EHR audit-trail metadata) were deliberately left out rather than faked — see `docs/LEARNING_LOG.md` §22/§23 for what's out of scope and why
- The "second opinion" ML model is trained on made-up practice data, not real reviewer decisions
- Nobody has reviewed any flagged audit yet, so the risk thresholds haven't been validated against real judgment
- On this dev machine, one audit takes 1-3+ minutes (local AI model on modest hardware) — a hosted API would be much faster
- Extraction (turning free text into structured data) fails on a meaningful fraction of real notes with the current larger checklist — a real, open reliability issue, not hidden
- A few other known bugs are documented, not hidden — see `docs/LEARNING_LOG.md`'s numbered sections for the full, honest list, including things that were tried and only partially fixed

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate        # Windows
pip install -r requirements.txt

# local LLM
ollama pull llama3.2:3b
ollama serve                  # if not already running
```

Uploading PDFs/photos (not plain text) needs two extra tools installed on your system — on Windows:
```powershell
winget install --id UB-Mannheim.TesseractOCR    # reads text out of images
winget install --id oschwartz10612.Poppler      # renders scanned PDF pages to images first
```
Plain `.txt` and `.docx` uploads work fine without either of these.

Optional `.env` file (all of this has sensible defaults if you skip it):
```
LLM_PROVIDER=ollama           # or "gemini" once you have a Google API key
OLLAMA_MODEL=llama3.2:3b
OLLAMA_NUM_CTX=8192           # how much text the local model can read at once
OLLAMA_NUM_GPU=999            # 999 = use your GPU fully, 0 = CPU only
GOOGLE_API_KEY=...            # only needed if LLM_PROVIDER=gemini

# Optional: LangSmith tracing (see every AI call's latency/cost). Leave blank to skip.
LANGCHAIN_TRACING_V2=true
LANGCHAIN_API_KEY=...
LANGCHAIN_PROJECT=medical-record-auditor
```

## Running it

```bash
# 1. start the backend (in one terminal)
uvicorn src.api:app --reload

# 2. start the dashboard (in a second terminal)
streamlit run dashboard/app.py
```

Then open **http://localhost:8501** in your browser — that's the dashboard shown in the screenshots above. The backend API runs at **http://localhost:8000** (its docs are at http://localhost:8000/docs).

A few optional extras, run from the project's root folder:

```bash
# Fill the dashboard with example audits so it's not empty the first time you open it
# (slow -- each note is a real AI call, expect 1-3+ minutes per note)
python -m scripts.seed_dashboard

# Rebuild the 46-rule active rule set from scratch (only needed if you edit
# scripts/build_active_rules.py's rule list)
python -m scripts.build_active_rules

# Train the "second opinion" ML model (takes seconds, no AI calls needed)
python -m src.ml.train

# Check how well the system's own outputs hold up (needs real seeded audits first)
python -m scripts.slo_scorecard

# Run the automated test suite
pytest tests/ -v
```

## Where things live

| Folder/file | What's in it |
|---|---|
| `src/agents/` | Each AI/logic step (extraction, compliance, evidence, consistency, critic, ML risk, report, triage) |
| `src/graph.py` | Wires all the steps together into one pipeline |
| `src/rules_engine.py` | Loads and checks the 46 active documentation rules |
| `src/ingestion.py` | Turns an uploaded PDF/photo/Word doc into plain text |
| `data/guidelines/compliance_rules_active.csv` | The 46 rules actually used to score notes (100% automated) |
| `data/guidelines/compliance_rules_full.csv` | A larger, 258-rule reference library (only some of it automated) — kept for citation completeness, not scored against |
| `data/guidelines/corpus.json` | Real CMS guideline text used as evidence |
| `data/sample_notes/` | 45 real example clinical notes to try the system on |
| `dashboard/app.py` | The Streamlit dashboard shown above |
| `storage/` | Where completed audits and reviewer feedback get saved (plain text files, no database) |
| `models/` | The trained "second opinion" ML model |

## Want the full technical story?

This README is the quick version. Everything — every design decision, every bug found and how it was (or wasn't) fixed, every honest limitation — is written up in detail here:

- **[docs/LEARNING_LOG.md](docs/LEARNING_LOG.md)** — a full build log, one numbered section per component/decision, explaining *why* things were built the way they were
- **[docs/INTERVIEW_QUESTIONS.md](docs/INTERVIEW_QUESTIONS.md)** — viva/interview-style Q&A tied to real decisions in this repo, good for understanding the reasoning quickly

## Scoring formula, for reference

```
Compliance Score = 0.4 × Completeness + 0.4 × Guideline Compliance + 0.2 × Evidence Quality
```

Risk level (LOW/MEDIUM/HIGH) comes from that score, then can only be escalated upward — never downward — if the fact-checking step found a contradiction. The exact thresholds are provisional defaults, not yet validated against real reviewer judgment (see the "Is this ready to trust" section above).
