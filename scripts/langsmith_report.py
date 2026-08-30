"""
Pulls recent traces from LangSmith and prints the per-agent
latency/token/error table this project's write-up wants -- the same shape
as the base paper's own per-agent performance table.

Requires LANGCHAIN_TRACING_V2/LANGCHAIN_API_KEY/LANGCHAIN_PROJECT to be
set (see README.md) AND at least one audit to have already run with
tracing enabled, so there's real trace data to summarize.

NOTE: written against the documented langsmith Client API, but not
verified against a live project (this development environment has no
LangSmith API key) -- if a field name below doesn't match what your
installed langsmith version's Run object actually exposes, check
`run.dict()` for one real run first and adjust accordingly. This is the
same honesty this project applies everywhere else: better to say plainly
"built but not live-verified" than to imply it's been tested when it
hasn't.

Usage:  python -m scripts.langsmith_report [--project NAME] [--limit N]
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from dotenv import load_dotenv  # noqa: E402

load_dotenv()

NODE_NAMES = {"audit", "extract", "compliance", "evidence", "consistency", "critic", "ml_risk", "finalize"}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--project", default=os.getenv("LANGCHAIN_PROJECT", "medical-record-auditor"))
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()

    if not os.getenv("LANGCHAIN_API_KEY"):
        print("LANGCHAIN_API_KEY is not set -- nothing to report. See README.md's LangSmith section.")
        return

    from langsmith import Client

    client = Client()
    runs = list(client.list_runs(project_name=args.project, limit=args.limit))

    if not runs:
        print(f"No runs found in project {args.project!r}. Run some audits with tracing enabled first.")
        return

    stats: dict[str, dict] = defaultdict(lambda: {"count": 0, "errors": 0, "total_latency": 0.0, "total_tokens": 0})

    for run in runs:
        name = run.name
        if name not in NODE_NAMES:
            continue  # skip raw LLM-call spans etc.; we only want our own named nodes

        s = stats[name]
        s["count"] += 1
        if run.error:
            s["errors"] += 1
        if run.start_time and run.end_time:
            s["total_latency"] += (run.end_time - run.start_time).total_seconds()
        # Token usage typically lives under run.total_tokens for LLM runs, or
        # nested in run.extra["usage_metadata"] depending on langsmith version --
        # this tries the common cases and falls back to 0 rather than crashing.
        tokens = getattr(run, "total_tokens", None)
        if tokens is None and run.extra:
            tokens = run.extra.get("usage_metadata", {}).get("total_tokens", 0)
        s["total_tokens"] += tokens or 0

    print(f"\nProject: {args.project}  ({len(runs)} runs inspected)\n")
    print(f"{'Agent':<14}{'Runs':<8}{'Avg Latency (s)':<18}{'Total Tokens':<14}{'Error Rate':<12}")
    print("-" * 66)
    for name in NODE_NAMES:
        s = stats.get(name)
        if not s or s["count"] == 0:
            continue
        avg_latency = s["total_latency"] / s["count"]
        error_rate = s["errors"] / s["count"] * 100
        print(f"{name:<14}{s['count']:<8}{avg_latency:<18.2f}{s['total_tokens']:<14}{error_rate:<12.1f}")


if __name__ == "__main__":
    main()
