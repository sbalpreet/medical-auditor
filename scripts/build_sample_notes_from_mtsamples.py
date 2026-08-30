"""
One-time data-curation script (Phase 5 -> real data): turns a stratified
sample of the public "Medical Transcriptions" dataset (mtsamples.csv) into
data/sample_notes/*.txt, replacing the 5 hand-written synthetic notes that
seeded the project through Phases 1-5.

Why this dataset and not something else: mtsamples.csv rows whose
medical_specialty is an actual clinic/encounter note type (not a pure
operative report or a radiology image report) already look exactly like
what this project's rule engine expects to score -- free text containing
(some subset of) chief complaint, HPI, history, medications, assessment,
plan, follow-up. Using them unmodified (no reformatting) is deliberate:
the Extraction Agent's whole job is robustness to messy real-world
free text, so leaving the original transcription formatting alone is a
more honest test than cleaning it up first.

Run once: `python -m scripts.build_sample_notes_from_mtsamples`
Deterministic: same --seed always picks the same rows, so this is
reproducible and safe to re-run if you want a different --n later.
"""
from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

MTSAMPLES_CSV = Path("C:/Users/balpreet singh/Downloads/mtsamples (1).csv")
OUTPUT_DIR = Path(__file__).resolve().parent.parent / "data" / "sample_notes"

# Specialties kept to those that are genuinely encounter/visit notes -- the
# kind of text that has (some subset of) HPI, history, meds, assessment,
# plan, follow-up. Pure operative reports (Surgery), imaging reports
# (Radiology), and correspondence (Letters) don't have that shape, so
# scoring them against this project's rule set wouldn't mean anything.
ENCOUNTER_SPECIALTIES = [
    "Consult - History and Phy.",
    "SOAP / Chart / Progress Notes",
    "Office Notes",
    "General Medicine",
    "Emergency Room Reports",
    "Cardiovascular / Pulmonary",
    "Gastroenterology",
    "Neurology",
    "Urology",
    "Nephrology",
    "Endocrinology",
    "ENT - Otolaryngology",
    "Obstetrics / Gynecology",
    "Pediatrics - Neonatal",
    "Psychiatry / Psychology",
    "Pain Management",
    "Dermatology",
]

MIN_LEN = 500   # below this, there's usually not enough content to score any rule section
MAX_LEN = 4000  # keep well under OLLAMA_NUM_CTX=4096 tokens' worth of headroom for prompt + output


def slugify(text: str) -> str:
    text = re.sub(r"[^a-zA-Z0-9]+", "_", text.strip().lower())
    return re.sub(r"_+", "_", text).strip("_")[:40]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=45, help="how many notes to select")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    df = pd.read_csv(MTSAMPLES_CSV)
    df["transcription"] = df["transcription"].astype(str)
    df["tlen"] = df["transcription"].str.len()

    pool = df[
        df["medical_specialty"].str.strip().isin(ENCOUNTER_SPECIALTIES)
        & (df["tlen"] >= MIN_LEN)
        & (df["tlen"] <= MAX_LEN)
    ].copy()

    # Stratified sample: proportional-ish per specialty, so no single
    # specialty (e.g. the large Cardiovascular/Pulmonary bucket) crowds out
    # the smaller ones -- want breadth across specialties, same reasoning
    # as wanting breadth across documentation-quality levels.
    per_specialty = max(1, args.n // pool["medical_specialty"].nunique())
    picked = (
        pool.groupby("medical_specialty", group_keys=False)
        .apply(lambda g: g.sample(min(len(g), per_specialty), random_state=args.seed))
    )
    if len(picked) < args.n:
        remaining = pool.drop(picked.index)
        picked = pd.concat([
            picked,
            remaining.sample(min(len(remaining), args.n - len(picked)), random_state=args.seed),
        ])
    picked = picked.sample(min(args.n, len(picked)), random_state=args.seed).reset_index(drop=True)

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    for old_file in OUTPUT_DIR.glob("*.txt"):
        old_file.unlink()

    for i, row in picked.iterrows():
        specialty_slug = slugify(row["medical_specialty"])
        sample_slug = slugify(str(row["sample_name"]))
        filename = f"note_{i+1:02d}_{specialty_slug}_{sample_slug}.txt"
        (OUTPUT_DIR / filename).write_text(row["transcription"].strip() + "\n", encoding="utf-8")

    print(f"Wrote {len(picked)} real notes to {OUTPUT_DIR}")
    print(picked["medical_specialty"].value_counts())


if __name__ == "__main__":
    main()
