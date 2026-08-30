"""
Minimal, hand-rolled RAG retrieval — no vector database library.

What "RAG" (Retrieval-Augmented Generation) means here, concretely:
  1. Turn every guideline passage into a vector of numbers (an "embedding")
     that captures its *meaning* — similar meanings end up as similar
     vectors, even if the wording is completely different.
  2. Turn the query (a compliance finding, e.g. "Document symptom
     severity") into a vector the same way.
  3. Find which guideline vector is closest to the query vector.
  4. Hand that guideline passage to the LLM/report as grounding evidence,
     instead of letting the LLM just assert a citation from memory.

Tools like FAISS/Pinecone/Chroma exist to do step 3 fast over millions of
vectors using approximate-nearest-neighbor search. We have ~10 guideline
passages. Millions-of-vectors machinery would be pure overhead here and
would hide the one idea worth actually understanding: similarity search is
just "which vector points in roughly the same direction as mine." A plain
Python loop computing cosine similarity against every passage IS the
correct algorithm for a corpus this small (this is literally what FAISS's
"flat index" mode does internally, minus the approximation tricks that
only pay off at large scale).
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
from langchain_ollama import OllamaEmbeddings

from src.config import OLLAMA_BASE_URL, OLLAMA_NUM_GPU, call_model

CORPUS_PATH = Path(__file__).resolve().parent.parent / "data" / "guidelines" / "corpus.json"
EMBEDDING_MODEL = "nomic-embed-text"


def embed_text(text: str) -> np.ndarray:
    """Turn one string into one embedding vector (a numpy array of floats)."""
    # num_gpu=OLLAMA_NUM_GPU (0, i.e. CPU-only, by default): same reliability
    # reasoning as the chat model in config.py -- consistent settings across
    # every local Ollama call, chat or embedding.
    embedder = OllamaEmbeddings(model=EMBEDDING_MODEL, base_url=OLLAMA_BASE_URL, num_gpu=OLLAMA_NUM_GPU)
    vector = call_model(lambda: embedder.embed_query(text))  # see config.call_model() -- same local single-GPU protection as chat calls
    return np.array(vector, dtype=np.float32)


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    """
    How similar two vectors' *directions* are, ignoring their length.
    Ranges from -1 (opposite) to 1 (identical direction); for text
    embeddings, values are typically 0 to 1, and "closer to 1" means
    "more semantically similar."

    Formula: cos(angle between a and b) = (a . b) / (|a| * |b|)
    "a . b" is the dot product (multiply matching positions, sum them).
    "|a|" is the vector's length (Euclidean norm).
    """
    dot_product = float(np.dot(a, b))
    magnitude = float(np.linalg.norm(a) * np.linalg.norm(b))
    if magnitude == 0:
        return 0.0
    return dot_product / magnitude


class GuidelineCorpus:
    """
    Loads data/guidelines/corpus.json once and embeds every passage once.
    Embedding is the slow part (one call to the local model per passage),
    so we do it a single time when the corpus is first used, then reuse
    those vectors for every query for the rest of the process's life —
    a simple in-memory cache. There's no need to persist it to disk: with
    only ~10 short passages, re-embedding on the next process start takes
    a couple of seconds, which isn't worth the complexity of a cache file
    that could silently go stale if corpus.json changes.
    """

    def __init__(self) -> None:
        self._passages: list[dict] = json.loads(CORPUS_PATH.read_text(encoding="utf-8"))
        self._vectors: list[np.ndarray] | None = None  # filled in lazily by _ensure_embedded()

    def _ensure_embedded(self) -> None:
        if self._vectors is None:
            self._vectors = [embed_text(p["text"]) for p in self._passages]

    def search(self, query: str, top_k: int = 1) -> list[dict]:
        """Return the top_k most similar passages to `query`, each with a similarity score."""
        self._ensure_embedded()
        query_vector = embed_text(query)

        scored = [
            {**passage, "similarity": cosine_similarity(query_vector, vector)}
            for passage, vector in zip(self._passages, self._vectors)
        ]
        scored.sort(key=lambda p: p["similarity"], reverse=True)
        return scored[:top_k]


# Module-level singleton: every caller shares one embedded corpus instead of
# re-embedding it per request. Simple and fine for a single-process app;
# a multi-process deployment would instead embed the corpus once offline
# and load pre-computed vectors, but that's a scale problem we don't have yet.
_corpus: GuidelineCorpus | None = None


def get_corpus() -> GuidelineCorpus:
    global _corpus
    if _corpus is None:
        _corpus = GuidelineCorpus()
    return _corpus
