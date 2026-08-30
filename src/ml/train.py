"""
Trains and compares three classifiers on the synthetic risk dataset, then
saves the best one to models/risk_model.joblib for ml_risk_agent.py to load.

Why these three models specifically (a standard progression in tabular ML,
worth understanding rather than memorizing):

  Logistic Regression -- a LINEAR model: predicts risk as a weighted sum of
    features, same shape as compliance_score_from()'s hand-picked formula,
    except the weights are LEARNED from data instead of guessed. The
    simplest, most interpretable baseline -- if a fancier model can't beat
    this, the extra complexity isn't earning its keep.

  Random Forest -- an ensemble of decision trees, each trained on a random
    subset of rows/features and voting together. Captures NON-LINEAR
    interactions between features (e.g. "high evidence_quality only
    matters when documentation_completeness is also decent" is a pattern
    a linear model can't express but a tree can). Still reasonably
    interpretable via feature_importances_.

  XGBoost -- gradient-boosted trees: instead of averaging independent
    trees like Random Forest, each new tree is trained specifically to
    correct the previous trees' mistakes. Usually the strongest raw
    performance on small-to-medium tabular data (which is exactly what
    this is), at the cost of being the least directly interpretable of
    the three.

Run with:  python -m src.ml.train
"""
from __future__ import annotations

import json
from pathlib import Path

import joblib
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix, f1_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from xgboost import XGBClassifier

from src.ml.dataset import generate
from src.ml.features import FEATURE_NAMES

MODELS_DIR = Path(__file__).resolve().parent.parent.parent / "models"
MODEL_PATH = MODELS_DIR / "risk_model.joblib"
METRICS_PATH = MODELS_DIR / "risk_model_metrics.json"


def _build_models() -> dict[str, object]:
    return {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "random_forest": RandomForestClassifier(n_estimators=200, max_depth=8, random_state=42),
        "xgboost": XGBClassifier(
            n_estimators=200, max_depth=4, learning_rate=0.1,
            eval_metric="mlogloss", random_state=42,
        ),
    }


def train_and_compare(n_samples: int = 1500, seed: int = 42) -> dict:
    df = generate(n_samples=n_samples, seed=seed)

    X = df[FEATURE_NAMES]
    label_encoder = LabelEncoder()
    y = label_encoder.fit_transform(df["risk_label"])  # LOW/MEDIUM/HIGH -> 0/1/2; XGBoost requires numeric labels

    # stratify=y keeps the LOW/MEDIUM/HIGH proportions the same in train
    # and test splits -- otherwise a random split could leave the test set
    # with almost no HIGH examples, making its metrics meaningless.
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, stratify=y, random_state=seed)

    results = {}
    fitted_models = {}

    for name, model in _build_models().items():
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        report = classification_report(
            y_test, y_pred, target_names=label_encoder.classes_, output_dict=True, zero_division=0
        )
        macro_f1 = f1_score(y_test, y_pred, average="macro")

        results[name] = {
            "macro_f1": round(macro_f1, 4),
            "accuracy": round(report["accuracy"], 4),
            "per_class": {
                cls: {"precision": round(report[cls]["precision"], 4),
                      "recall": round(report[cls]["recall"], 4),
                      "f1": round(report[cls]["f1-score"], 4)}
                for cls in label_encoder.classes_
            },
            "confusion_matrix": confusion_matrix(y_test, y_pred).tolist(),
        }
        fitted_models[name] = model

    best_name = max(results, key=lambda name: results[name]["macro_f1"])
    best_model = fitted_models[best_name]

    MODELS_DIR.mkdir(exist_ok=True)
    joblib.dump({
        "model": best_model,
        "model_name": best_name,
        "label_encoder": label_encoder,
        "feature_names": FEATURE_NAMES,
        "trained_on": "synthetic",  # honesty flag ml_risk_agent.py surfaces in every prediction it makes
        "n_samples": n_samples,
        "seed": seed,
    }, MODEL_PATH)

    summary = {"best_model": best_name, "results": results, "n_samples": n_samples, "seed": seed}
    METRICS_PATH.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _print_summary(summary: dict) -> None:
    print(f"\nTrained on {summary['n_samples']} synthetic samples (seed={summary['seed']})\n")
    print(f"{'Model':<22}{'Accuracy':<12}{'Macro F1':<12}")
    print("-" * 46)
    for name, r in summary["results"].items():
        marker = " <- best" if name == summary["best_model"] else ""
        print(f"{name:<22}{r['accuracy']:<12}{r['macro_f1']:<12}{marker}")
    print(f"\nBest model ({summary['best_model']}) saved to {MODEL_PATH}")
    print(f"Full metrics written to {METRICS_PATH}")


if __name__ == "__main__":
    summary = train_and_compare()
    _print_summary(summary)
