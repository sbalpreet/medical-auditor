"""
ML Risk Agent (Phase 4).

Loads the model trained by src/ml/train.py and predicts a risk label from
the SAME features the rule-based Critic Agent already computed for this
audit (see src/ml/features.py). This is deliberately a SUPPLEMENTARY
signal, not a replacement for critic_agent.decide() -- the final
AuditReport.risk_level is still the deterministic rule-based decision;
this agent's output goes into separate ml_predicted_risk /
ml_risk_confidence fields, so a reader can directly compare "what the
fixed rules say" against "what a model trained on (synthetic) data says"
for the same note. That comparison -- do they agree, and when they don't,
why -- is itself a legitimate thing to report and discuss in the paper.

Also deliberately NOT wired to ever crash the pipeline: if no model has
been trained yet (models/risk_model.joblib doesn't exist), predict()
returns (None, None, explanation) instead of raising, and graph.py treats
that as "no ML prediction available for this run" -- an ML model is an
enhancement on top of the rule-based pipeline, not a dependency of it.
"""
from __future__ import annotations

from pathlib import Path

import joblib
import pandas as pd

from src.ml.features import FEATURE_NAMES, build_feature_vector
from src.schemas import ComplianceFinding, ConsistencyFinding, SectionScore

MODEL_PATH = Path(__file__).resolve().parent.parent.parent / "models" / "risk_model.joblib"

SYNTHETIC_MODEL_NOTE = (
    "This prediction comes from a model trained on SYNTHETIC data (see src/ml/dataset.py) "
    "-- there is no real reviewer-labeled outcome data yet. Treat this as a demonstration "
    "of the ML pipeline, not a validated risk signal, until it is retrained on real "
    "human-in-the-loop feedback (Phase 5)."
)

_bundle: dict | None = None
_load_attempted = False


def _load_bundle() -> dict | None:
    global _bundle, _load_attempted
    if not _load_attempted:
        _load_attempted = True
        if MODEL_PATH.exists():
            _bundle = joblib.load(MODEL_PATH)
    return _bundle


def predict(
    documentation_completeness: float,
    evidence_quality: float,
    findings: list[ComplianceFinding],
    consistency_findings: list[ConsistencyFinding],
    section_scores: list[SectionScore],
) -> tuple[str | None, float | None, str]:
    """
    Returns (predicted_risk_label, confidence, note). Both prediction
    fields are None if no trained model is available yet -- callers
    should treat that as "skip this," not as an error.
    """
    bundle = _load_bundle()
    if bundle is None:
        return None, None, (
            f"No trained ML risk model found at {MODEL_PATH}. "
            "Run `python -m src.ml.train` to train one."
        )

    feature_vector = build_feature_vector(
        documentation_completeness, evidence_quality, findings, consistency_findings, section_scores
    )
    # A one-row DataFrame with FEATURE_NAMES as columns, not a bare list --
    # the model was trained on a DataFrame with these exact column names
    # (see train.py), and scikit-learn warns (rightly) if you predict from
    # unnamed columns instead: column ORDER matching isn't enough evidence
    # that you're feeding it the right data, matching NAMES is.
    X = pd.DataFrame([feature_vector], columns=FEATURE_NAMES)
    probabilities = bundle["model"].predict_proba(X)[0]
    predicted_index = probabilities.argmax()
    predicted_label = bundle["label_encoder"].inverse_transform([predicted_index])[0]
    confidence = round(float(probabilities[predicted_index]), 4)

    note = f"Predicted by {bundle['model_name']} (trained on {bundle['n_samples']} synthetic samples). {SYNTHETIC_MODEL_NOTE}"
    return predicted_label, confidence, note
