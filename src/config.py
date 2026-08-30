"""
LLM provider switch.

Today: LLM_PROVIDER=ollama (local, free, for development).
At deploy time: set LLM_PROVIDER=gemini and GOOGLE_API_KEY, and this module
returns a ChatGoogleGenerativeAI instead -- no other file in the codebase
needs to change, because every agent asks get_llm() for its model instead
of constructing one itself.
"""
from __future__ import annotations

import os
import threading
import time
from contextlib import nullcontext
from typing import Callable, TypeVar
from dotenv import load_dotenv

load_dotenv()

LLM_PROVIDER = os.getenv("LLM_PROVIDER", "ollama")
OLLAMA_MODEL = os.getenv("OLLAMA_MODEL", "llama3.2:3b")
OLLAMA_BASE_URL = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
GEMINI_MODEL = os.getenv("GEMINI_MODEL", "gemini-2.0-flash")

# How many tokens of context (prompt + response) Ollama reserves KV-cache
# memory for, per request. Originally capped at 4096 when every prompt in
# this project (schema dump + few-shot example + a short clinical note)
# was a few hundred to ~1500 tokens -- comfortably inside that limit.
# Phase 6's expanded ExtractedNote schema (25 fields, see
# docs/LEARNING_LOG.md #22) grew the Extraction Agent's system prompt
# alone to ~2,770 tokens; add a real note (up to ~1000 tokens, see
# scripts/build_sample_notes_from_mtsamples.py's MAX_LEN) plus a much
# larger JSON response now that there's more to fill in, and 4096 total
# was genuinely at risk of truncating real extractions. Raised to 8192 --
# more VRAM reserved per request on this project's memory-constrained dev
# GPU (a 4GB GTX 1650, see §14), a real cost, but a silently truncated
# extraction is a worse failure than slightly higher VRAM use.
OLLAMA_NUM_CTX = int(os.getenv("OLLAMA_NUM_CTX", "8192"))

# How many model layers Ollama offloads to the GPU. 0 = CPU-only, a large
# number (e.g. 999) = offload everything.
#
# This project's dev machine has BOTH a memory-constrained GPU (4GB
# GTX 1650) AND, it turned out, a memory-constrained CPU path too: total
# system RAM is 8GB, and background applications routinely leave under
# 1GB free -- CPU-only inference needs ~2.4GB free RAM just to load this
# model, so it failed with "model requires more system memory than is
# available" as soon as the machine was under its normal load, not just
# under some unusual spike. See docs/LEARNING_LOG.md for the full
# investigation: neither GPU nor CPU is unconditionally safe on hardware
# this constrained -- whichever path you pick, watch actual available
# resources (`nvidia-smi` for VRAM, Task Manager / `wmic OS get
# FreePhysicalMemory` for RAM) rather than assuming headroom. Default here
# is full GPU offload, since GPU crashes were concurrency/context-size
# related and fixable (ollama_guard(), OLLAMA_NUM_CTX above); the RAM
# shortage that broke CPU-only mode is outside this codebase's control --
# closing memory-heavy background applications before a run is the actual
# fix for that one, not a setting.
OLLAMA_NUM_GPU = int(os.getenv("OLLAMA_NUM_GPU", "999"))

# Document ingestion (Phase 5+, see src/ingestion.py): OCR needs the
# Tesseract engine and, for scanned/image-based PDFs, poppler (to render
# PDF pages to images before OCR) -- both are system binaries, not pip
# packages, so they need an actual path, not just `pip install`. Defaults
# below match this project's dev machine (installed via winget:
# UB-Mannheim.TesseractOCR and oschwartz10612.Poppler); override via env
# vars on a different machine rather than editing this file.
TESSERACT_CMD = os.getenv("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")
POPPLER_PATH = os.getenv(
    "POPPLER_PATH",
    r"C:\Users\balpreet singh\AppData\Local\Microsoft\WinGet\Packages\oschwartz10612.Poppler_Microsoft.Winget.Source_8wekyb3d8bbwe\poppler-25.07.0\Library\bin",
)


def get_llm(temperature: float = 0.0):
    """Return a LangChain chat model for the currently configured provider."""
    if LLM_PROVIDER == "ollama":
        from langchain_ollama import ChatOllama

        return ChatOllama(
            model=OLLAMA_MODEL,
            base_url=OLLAMA_BASE_URL,
            temperature=temperature,
            num_ctx=OLLAMA_NUM_CTX,
            num_gpu=OLLAMA_NUM_GPU,
        )

    if LLM_PROVIDER == "gemini":
        # Installed only when needed: `pip install langchain-google-genai`
        from langchain_google_genai import ChatGoogleGenerativeAI

        return ChatGoogleGenerativeAI(model=GEMINI_MODEL, temperature=temperature)

    raise ValueError(f"Unknown LLM_PROVIDER: {LLM_PROVIDER!r}. Use 'ollama' or 'gemini'.")


# One process-wide lock, shared by every caller that talks to a local Ollama
# model (chat or embeddings) -- see ollama_guard() below for why it exists.
_ollama_lock = threading.Lock()


def ollama_guard():
    """
    A context manager to wrap around any call to a local Ollama model.

    Why this exists: since Phase 3, the LangGraph coordinator runs the
    Extraction Agent and Consistency Agent concurrently (they're
    independent branches -- see graph.py). Each is a separate LLM call.
    On a hosted API that's fine, even desirable (real parallelism, lower
    latency). On a single consumer GPU running Ollama locally (this
    project was developed against a 4GB GTX 1650), two concurrent
    inference requests can exceed available VRAM and crash the whole
    Ollama server with "cudaMalloc failed: out of memory" -- taking down
    BOTH branches, not just the one that "lost."

    This lock forces every local Ollama call (chat completions in
    llm_json.py, embeddings in embeddings.py) to run one at a time,
    regardless of how many graph nodes are logically ready to run
    concurrently. It's a resource-contention fix, not a graph-design fix:
    the graph's parallel topology stays exactly as designed (correct, and
    what you'd want against a properly-scaled backend) -- only the local
    hardware's actual capacity is respected. When LLM_PROVIDER=gemini this
    is a no-op (nullcontext): a hosted API is built to handle concurrent
    requests, so there's nothing to protect against.
    """
    return _ollama_lock if LLM_PROVIDER == "ollama" else nullcontext()


_T = TypeVar("_T")


def call_model(fn: Callable[[], _T], max_retries: int = 2, retry_delay: float = 3.0) -> _T:
    """
    THE single place every agent goes through to actually talk to a model
    -- chat completion or embedding, doesn't matter, `fn` is just a
    zero-argument callable that makes the real call (e.g.
    `lambda: llm.invoke(messages)` or `lambda: embedder.embed_query(text)`).
    Wraps two distinct concerns:

    1. ollama_guard() -- serializes concurrent calls against a local
       single-GPU Ollama server (see ollama_guard() above). Prevents two
       graph nodes' LLM calls from running at the literal same instant.

    2. Retry on transport failure -- even WITH that lock in place, this
       project's local Ollama setup (developed against a 4GB GTX 1650)
       was observed to occasionally crash its model runner subprocess
       mid-request, surfacing as a raw connection-reset error (not a
       malformed-JSON error). This is a DIFFERENT failure mode from the
       JSON-repair retry in llm_json.py, which handles the model
       responding with bad *content*; this handles the model not
       responding at all. In practice, waiting a few seconds and retrying
       recovers cleanly, because Ollama spins the runner subprocess back
       up on the next request. See docs/LEARNING_LOG.md for the full
       investigation -- it took three separate fixes (this one, the
       concurrency lock, and a smaller context window) to make local runs
       reliable, and each one taught something different about running
       LLMs against constrained local hardware versus a hosted API.

    A hosted API (Gemini) is far less likely to need #2, but retrying a
    transient network error is cheap insurance regardless of provider.
    """
    last_error: Exception | None = None
    for attempt in range(max_retries + 1):
        try:
            with ollama_guard():
                return fn()
        except Exception as e:  # noqa: BLE001 -- deliberately broad: we want to retry ANY transport-level failure, not just one specific exception type
            last_error = e
            if attempt < max_retries:
                time.sleep(retry_delay)
    assert last_error is not None
    raise last_error
