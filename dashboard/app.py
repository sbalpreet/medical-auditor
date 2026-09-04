"""
Analytics dashboard. Run with:  streamlit run dashboard/app.py

Three tabs, deliberately built differently to demonstrate the integration
patterns you'll want in the write-up:
  - "Run New Audit" calls the FastAPI backend over HTTP (the real service
    boundary a deployed system would use).
  - "Analytics" reads storage/audits.jsonl directly (fast local read for
    a research dashboard where a live API round-trip per chart isn't
    worth it).
  - "Review Queue" (Phase 5) is where human-in-the-loop actually happens:
    audits src/agents/triage.py flagged for review, with a form that
    writes structured FeedbackRecords to storage/feedback.jsonl -- the
    raw material that eventually replaces src/ml/dataset.py's synthetic
    training labels with real ones.
"""
from __future__ import annotations

import sys
from pathlib import Path

import pandas as pd
import plotly.express as px
import requests
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src import feedback_storage, storage  # noqa: E402
from src.schemas import AuditReport  # noqa: E402

API_URL = "http://localhost:8000"

st.set_page_config(page_title="Medical Record Auditor", layout="wide")
st.title("Medical Record Auditor — Documentation Compliance Dashboard")

tab_run, tab_analytics, tab_review = st.tabs(["Run New Audit", "Analytics", "Review Queue"])


# ---------------------------------------------------------------- Run tab
with tab_run:
    st.subheader("Audit a clinical note")
    input_mode = st.radio("Input method", ["Paste text", "Upload file"], horizontal=True)

    note_id = None
    note_text = None
    uploaded_file = None
    if input_mode == "Paste text":
        note_id = st.text_input("Note ID (optional)")
        note_text = st.text_area("Clinical note text", height=200,
                                  placeholder="Patient reports chest pain for 2 days...")
    else:
        uploaded_file = st.file_uploader(
            "Upload a document", type=["txt", "pdf", "png", "jpg", "jpeg", "docx"],
            help="PDFs and images are OCR'd automatically if they don't contain extractable text. "
                 "Typed/printed documents only -- see docs/LEARNING_LOG.md #21 for why handwriting isn't supported.",
        )

    if st.button("Run Audit", type="primary"):
        if input_mode == "Paste text" and not (note_text or "").strip():
            st.warning("Enter a clinical note first.")
        elif input_mode == "Upload file" and uploaded_file is None:
            st.warning("Upload a file first.")
        else:
            with st.spinner("Running Extraction -> Compliance -> Evidence -> Consistency -> Critic -> ML Risk -> Report agents... "
                             "(1-4 minutes on local Ollama -- see docs/LEARNING_LOG.md #22/#26 for measured latency)"):
                try:
                    # Timeouts set well above measured worst-case latency, not guessed: the
                    # SLO scorecard (scripts/slo_scorecard.py, see docs/LEARNING_LOG.md #22/#26)
                    # measured 198-209s for a single SHORT note on this project's local Ollama
                    # setup -- a real, known, documented limitation (AUDIT-007/010), not
                    # something a shorter client timeout should race against. Upload gets extra
                    # headroom on top for OCR (src/ingestion.py) when the file is a scanned PDF/image.
                    if input_mode == "Paste text":
                        resp = requests.post(
                            f"{API_URL}/audit",
                            json={"note_text": note_text, "note_id": note_id or None},
                            timeout=300,
                        )
                    else:
                        resp = requests.post(
                            f"{API_URL}/audit/upload",
                            files={"file": (uploaded_file.name, uploaded_file.getvalue())},
                            timeout=360,
                        )
                    resp.raise_for_status()
                    report = AuditReport.model_validate(resp.json())
                except requests.exceptions.ConnectionError:
                    st.error(f"Cannot reach API at {API_URL}. Start it with:\n\n"
                              "uvicorn src.api:app --reload")
                    report = None
                except requests.exceptions.HTTPError as e:
                    st.error(f"Audit failed: {e.response.text}")
                    report = None

            if report:
                if report.ingestion_method != "plain_text":
                    ocr_note = " (via OCR — verify against the original if anything looks off)" if report.ocr_used else ""
                    st.caption(f"📄 Ingested via `{report.ingestion_method}`{ocr_note}.")
                if report.likely_not_clinical_document:
                    st.error("⚠️ " + report.document_validity_note)
                col1, col2 = st.columns([1, 2])
                with col1:
                    st.metric("Compliance Score", f"{report.compliance_score}%")
                    risk_color = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}[report.risk_level]
                    st.markdown(f"**Risk Level (rule-based):** :{risk_color}[{report.risk_level}]")
                    if report.ml_predicted_risk is not None:
                        ml_color = {"LOW": "green", "MEDIUM": "orange", "HIGH": "red"}[report.ml_predicted_risk]
                        agree = "agrees" if report.ml_predicted_risk == report.risk_level else "DISAGREES"
                        st.markdown(f"**Risk Level (ML model):** :{ml_color}[{report.ml_predicted_risk}] "
                                    f"({report.ml_risk_confidence * 100:.0f}% confidence, {agree})")
                        st.caption(report.ml_risk_note)
                    if report.evidence_quality is not None:
                        st.metric("Evidence Quality (E)", f"{report.evidence_quality * 100:.1f}%",
                                   help="Average similarity between each finding and its best-matching guideline passage.")
                    if report.human_review_required:
                        st.warning("🔎 Flagged for human review: " + " ".join(report.human_review_reasons))
                    st.caption(report.scoring_note)

                with col2:
                    df_sections = pd.DataFrame([s.model_dump() for s in report.section_scores])
                    df_sections["completeness_pct"] = df_sections["completeness"] * 100
                    fig = px.bar(df_sections, x="completeness_pct", y="section", orientation="h",
                                 range_x=[0, 100], labels={"completeness_pct": "Completeness (%)", "section": ""})
                    st.plotly_chart(fig, use_container_width=True)

                if report.consistency_findings:
                    st.subheader("Contradictions (Consistency Agent)")
                    st.caption("Quote-grounded, but relationship judgments can still be wrong -- see docs/LEARNING_LOG.md §15. "
                               "Review the exact quotes yourself before trusting the escalation.")
                    for cf in report.consistency_findings:
                        st.markdown(f"- **[{cf.severity.upper()}]** {cf.explanation}")
                        st.caption(f"“{cf.statement_a}”  vs.  “{cf.statement_b}”")

                if report.critic_notes:
                    st.subheader("Critic Agent notes")
                    for note in report.critic_notes:
                        st.markdown(f"- {note}")

                st.subheader("Missing Documentation")
                if report.findings:
                    # Match each finding to its retrieved evidence by the shared
                    # "missing_item"/"finding" text -- evidence_agent.verify()
                    # produces exactly one EvidenceRecord per finding, in order.
                    evidence_by_finding = {e.finding: e for e in report.evidence}
                    for f in report.findings:
                        st.markdown(f"- **[{f.severity.upper()}]** {f.missing_item}")
                        ev = evidence_by_finding.get(f.missing_item)
                        if ev:
                            st.caption(f"Evidence ({ev.similarity * 100:.0f}% match, *{ev.source}*): \"{ev.retrieved_passage}\"")
                else:
                    st.success("No missing documentation identified.")

                st.subheader("Recommendations")
                for r in report.recommendations:
                    st.markdown(f"- {r}")

                if report.narrative_summary:
                    st.subheader("Auditor Summary")
                    st.write(report.narrative_summary)

                with st.expander("Extracted structured data (Extraction Agent output)"):
                    st.json(report.extracted.model_dump())


# ----------------------------------------------------------- Analytics tab
with tab_analytics:
    st.subheader("Audit history")
    reports = storage.load_all()

    if not reports:
        st.info("No audits recorded yet. Run some audits, or seed sample data with:\n\n"
                 "python -m scripts.seed_dashboard")
    else:
        df = pd.DataFrame([{
            "note_id": r.note_id,
            "compliance_score": r.compliance_score,
            "risk_level": r.risk_level,
            "n_findings": len(r.findings),
            "evidence_quality": r.evidence_quality,
            "n_contradictions": len(r.consistency_findings),
            "ml_predicted_risk": r.ml_predicted_risk,
        } for r in reports])

        c1, c2, c3, c4, c5 = st.columns(5)
        c1.metric("Total Records Audited", len(df))
        c2.metric("Average Compliance", f"{df['compliance_score'].mean():.1f}%")
        c3.metric("High Risk Records", f"{(df['risk_level'] == 'HIGH').mean() * 100:.1f}%")
        c4.metric("Avg Findings / Note", f"{df['n_findings'].mean():.1f}")
        if df["evidence_quality"].notna().any():
            c5.metric("Avg Evidence Quality", f"{df['evidence_quality'].mean() * 100:.1f}%")

        if df["ml_predicted_risk"].notna().any():
            with_ml = df[df["ml_predicted_risk"].notna()]
            agreement = (with_ml["ml_predicted_risk"] == with_ml["risk_level"]).mean() * 100
            st.metric("Rule-based vs. ML risk agreement", f"{agreement:.1f}% ({len(with_ml)} audits with an ML prediction)",
                       help="How often the deterministic Critic Agent and the ML risk model (trained on synthetic "
                            "data, see docs/LEARNING_LOG.md §16) reached the same risk_level for the same note.")

        col_a, col_b = st.columns(2)
        with col_a:
            st.markdown("**Compliance score distribution**")
            fig = px.histogram(df, x="compliance_score", nbins=10, range_x=[0, 100])
            st.plotly_chart(fig, use_container_width=True)

        with col_b:
            st.markdown("**Risk level distribution**")
            risk_counts = df["risk_level"].value_counts().reindex(["LOW", "MEDIUM", "HIGH"]).fillna(0)
            fig = px.bar(x=risk_counts.index, y=risk_counts.values,
                         labels={"x": "Risk Level", "y": "Count"},
                         color=risk_counts.index,
                         color_discrete_map={"LOW": "green", "MEDIUM": "orange", "HIGH": "red"})
            st.plotly_chart(fig, use_container_width=True)

        st.markdown("**Most common missing documentation**")
        all_findings = [f.missing_item for r in reports for f in r.findings]
        if all_findings:
            finding_counts = pd.Series(all_findings).value_counts().head(10)
            fig = px.bar(x=finding_counts.values, y=finding_counts.index, orientation="h",
                         labels={"x": "Occurrences", "y": ""})
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.write("No findings recorded — every audited note was fully compliant.")

        st.markdown("**Section-level completeness heatmap**")
        st.caption("Phase 6's rule set has multiple rules per section (e.g. 10 different HPI rules) -- "
                   "each cell is the AVERAGE completeness across every rule in that section for that note, "
                   "not a single rule's score.")
        section_rows = []
        for r in reports:
            for s in r.section_scores:
                section_rows.append({"note_id": r.note_id, "section": s.section, "completeness": s.completeness * 100})
        df_sections = pd.DataFrame(section_rows)
        # pivot_table (not pivot): Phase 6's rule set has several rules sharing one
        # section (e.g. 10 HPI-* rules all with section="HPI"), so (note_id, section)
        # is no longer unique the way it was under the old 8-rule set -- plain pivot()
        # raises "Index contains duplicate entries" on that. aggfunc="mean" averages
        # every rule in a section into one heatmap cell instead.
        pivot = df_sections.pivot_table(index="note_id", columns="section", values="completeness", aggfunc="mean")
        fig = px.imshow(pivot, color_continuous_scale="RdYlGn", zmin=0, zmax=100, aspect="auto")
        st.plotly_chart(fig, use_container_width=True)

        with st.expander("Raw audit records"):
            st.dataframe(df)


# --------------------------------------------------------- Review Queue tab
with tab_review:
    st.subheader("Human-in-the-loop review queue")
    st.caption("Audits flagged by src/agents/triage.py -- high risk, a rule/ML disagreement, or a "
               "contradiction worth double-checking (see docs/LEARNING_LOG.md §15 for why that last "
               "one specifically needs a human, not just another model, checking it). Submitting "
               "feedback here writes to storage/feedback.jsonl, the eventual replacement for the "
               "synthetic ML training labels in src/ml/dataset.py.")

    all_reports = storage.load_all()
    flagged_reports = [r for r in all_reports if r.human_review_required]
    all_feedback = feedback_storage.load_all()
    reviewed_note_ids = {f.note_id for f in all_feedback}

    c1, c2, c3 = st.columns(3)
    c1.metric("Flagged for review", len(flagged_reports))
    c2.metric("Already reviewed", len([r for r in flagged_reports if r.note_id in reviewed_note_ids]))
    if all_feedback:
        confirm_rate = sum(1 for f in all_feedback if f.verdict == "confirmed") / len(all_feedback) * 100
        c3.metric("Reviewer confirms system", f"{confirm_rate:.0f}%",
                   help="Of all feedback submitted, what fraction confirmed the system's original finding "
                        "(vs. marking it a false positive or correcting it).")

    if not flagged_reports:
        st.info("Nothing flagged for review right now. This tab fills in as audits with high risk, "
                "contradictions, or rule/ML disagreements come in.")
    else:
        options = [
            f"{'✅ ' if r.note_id in reviewed_note_ids else '🆕 '}{r.note_id} "
            f"({r.risk_level}, {len(r.human_review_reasons)} reason(s))"
            for r in flagged_reports
        ]
        selected = st.selectbox("Select an audit to review", options)
        report = flagged_reports[options.index(selected)]

        st.markdown("**Why this was flagged:**")
        for reason in report.human_review_reasons:
            st.markdown(f"- {reason}")

        with st.expander("Original note text"):
            st.text(report.raw_note)

        existing = feedback_storage.load_for_note(report.note_id)
        if existing:
            with st.expander(f"Existing feedback ({len(existing)} record(s))"):
                for fb in existing:
                    st.markdown(f"- **[{fb.target_type}]** {fb.target_description[:60]} -> **{fb.verdict}**"
                                + (f" (corrected to: {fb.corrected_value})" if fb.corrected_value else "")
                                + (f"  — _{fb.reviewer_notes}_" if fb.reviewer_notes else ""))

        st.markdown("---")
        with st.form(key=f"feedback_form_{report.note_id}"):
            st.markdown(f"**Risk level:** system said **{report.risk_level}**"
                        + (f" (ML said {report.ml_predicted_risk})" if report.ml_predicted_risk else ""))
            risk_verdict = st.radio(
                "Was the risk level correct?", ["confirmed", "false_positive", "corrected"],
                horizontal=True, key=f"risk_verdict_{report.note_id}",
            )
            risk_correction = None
            if risk_verdict == "corrected":
                risk_correction = st.selectbox("What should it have been?", ["LOW", "MEDIUM", "HIGH"],
                                                key=f"risk_correction_{report.note_id}")

            consistency_verdicts = {}
            if report.consistency_findings:
                st.markdown("**Contradictions found:**")
                for i, cf in enumerate(report.consistency_findings):
                    st.markdown(f"- [{cf.severity.upper()}] “{cf.statement_a}” vs. “{cf.statement_b}” — {cf.explanation}")
                    consistency_verdicts[i] = st.radio(
                        "Is this a real contradiction?", ["confirmed", "false_positive"],
                        horizontal=True, key=f"consistency_{report.note_id}_{i}",
                    )

            notes = st.text_area("Reviewer notes (optional)", key=f"notes_{report.note_id}")
            submitted = st.form_submit_button("Submit feedback")

            if submitted:
                feedback_storage.save(
                    note_id=report.note_id, target_type="risk_level",
                    target_description="Overall risk_level", original_value=report.risk_level,
                    verdict=risk_verdict, corrected_value=risk_correction, reviewer_notes=notes or None,
                )
                for i, cf in enumerate(report.consistency_findings):
                    if i in consistency_verdicts:
                        feedback_storage.save(
                            note_id=report.note_id, target_type="consistency_finding",
                            target_description=cf.explanation, original_value=cf.severity,
                            verdict=consistency_verdicts[i], reviewer_notes=notes or None,
                        )
                st.success("Feedback saved to storage/feedback.jsonl.")
                st.rerun()
