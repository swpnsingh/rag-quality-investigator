"""CLI for cited research answers, evaluation, and deterministic smoke checks."""

from __future__ import annotations

import argparse
import json
import os
import sys
from datetime import datetime, timezone
from pathlib import Path

from .agent import format_answer, run_agent
from .config import ROOT, Settings
from .corpus import extract_pages, load_manifest
from .evals import SMOKE_PATH, load_cases, run_comparison, run_evaluation, run_smoke
from .judge import OpenAIJudge
from .models import OpenAIModel
from .retriever import PaperRetriever
from .tracing import build_tracer, langfuse_configured
from .ui import serve


def _require_openai_key() -> None:
    if not os.getenv("OPENAI_API_KEY"):
        raise SystemExit("Set OPENAI_API_KEY in .env to run ask/evaluate/benchmark.")


def _save_trace(settings: Settings, tracer) -> Path:
    folder = settings.runtime_dir / "traces"
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / f"{tracer.trace_id}.json"
    path.write_text(json.dumps(tracer.to_dict(), indent=2), encoding="utf-8")
    return path


def cmd_ask(args: argparse.Namespace, settings: Settings) -> int:
    _require_openai_key()
    model = OpenAIModel(settings.openai_model)
    retriever = PaperRetriever(settings)
    try:
        tracer = build_tracer(force_local=args.local_trace)
        result = run_agent(args.query, model, retriever, settings, tracer)
        print(f"Query: {result.query}")
        print(f"Outcome: {result.outcome} ({result.stop_reason}, {result.steps} steps, model={result.model})")
        print(format_answer(result))
        print(f"\nTrace: {result.trace_url or result.trace_id}")
        print(f"Trace record: {_save_trace(settings, tracer)}")
        if args.json:
            print(json.dumps(result.to_dict(), indent=2))
    finally:
        retriever.close()
    return 0


def cmd_evaluate(args: argparse.Namespace, settings: Settings) -> int:
    _require_openai_key()
    model = OpenAIModel(settings.openai_model)
    retriever = PaperRetriever(settings)
    try:
        judge = OpenAIJudge(model.client, settings.openai_model) if args.judge else None
        run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
        output = settings.runtime_dir / "evals" / run_id
        summary = run_evaluation(settings, retriever, model, output, judge)
    finally:
        retriever.close()
    print(f"Evaluation cases: {summary['cases']}")
    for metric, result in summary["metrics"].items():
        rate = result["pass_rate"]
        print(f"  {metric}: {'n/a' if rate is None else f'{rate:.0%}'} ({result['checked']} checked)")
    print(f"Results: {output}")
    return 0


def cmd_benchmark(args: argparse.Namespace, settings: Settings) -> int:
    _require_openai_key()
    model = OpenAIModel(settings.openai_model)
    retriever = PaperRetriever(settings)
    try:
        judge = OpenAIJudge(model.client, settings.openai_model) if args.judge else None
        run_id = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H-%M-%SZ")
        output = settings.runtime_dir / "benchmarks" / run_id
        summary = run_comparison(settings, retriever, model, output, judge)
    finally:
        retriever.close()

    print(f"Benchmark cases: {summary['cases']}")
    for approach, result in summary["approaches"].items():
        performance = result["performance"]
        print(
            f"{approach}: p95={performance['p95_latency_ms']} ms, "
            f"tokens={performance['total_tokens']}"
        )
        for metric, score in result["metrics"].items():
            rate = score["pass_rate"]
            print(f"  {metric}: {'n/a' if rate is None else f'{rate:.0%}'} ({score['checked']} checked)")
    print("Paired delta (agent - vanilla RAG):")
    for metric, comparison in summary["paired_comparison"].items():
        delta = comparison["delta_percentage_points"]
        formatted = "n/a" if delta is None else f"{delta:+.1f} pp"
        print(f"  {metric}: {formatted} ({comparison['paired_cases']} paired)")
    print(f"Results: {output}")
    return 0


def cmd_smoke(settings: Settings) -> int:
    results = run_smoke(settings)
    print(f"Smoke cases: {len(results)}")
    for case, result in results:
        print(f"  PASS {case['case_id']} ({result.outcome})")
    return 0


def cmd_doctor(settings: Settings) -> int:
    records, pages = extract_pages(settings.papers_dir)
    configured = langfuse_configured()
    print(f"papers:         {len(records)} verified, {len(pages)} text pages")
    print(f"embedding:      {settings.embedding_model}@{settings.embedding_revision[:12]}")
    print(f"chunking:       page-bounded {settings.chunk_tokens} tokens, overlap {settings.chunk_overlap}")
    print("vector store:   local Qdrant")
    print(f"answer model:   {settings.openai_model}")
    print(f"OpenAI key:     {'set' if os.getenv('OPENAI_API_KEY') else 'missing'}")
    print(f"Langfuse:       {'configured' if configured else 'local JSON traces'}")
    print(f"eval cases:     {len(load_cases())}")
    print(f"smoke fixture:  {SMOKE_PATH}")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="rag-quality-agent", description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)

    ask = subparsers.add_parser("ask", help="Ask a research question")
    ask.add_argument("query")
    ask.add_argument("--local-trace", action="store_true", help="Keep tracing local even if Langfuse is configured")
    ask.add_argument("--json", action="store_true", help="Also print the structured result")
    ask.set_defaults(func=lambda args, settings: cmd_ask(args, settings))

    evaluate = subparsers.add_parser("evaluate", help="Run the authored evaluation set")
    evaluate.add_argument("--judge", action="store_true", help="Use an OpenAI LLM judge for answer correctness")
    evaluate.set_defaults(func=lambda args, settings: cmd_evaluate(args, settings))

    benchmark = subparsers.add_parser(
        "benchmark",
        help="Compare single-pass Vanilla RAG with the bounded agent on shared cases",
    )
    benchmark.add_argument("--judge", action="store_true", help="Use an OpenAI LLM judge for answer correctness")
    benchmark.set_defaults(func=lambda args, settings: cmd_benchmark(args, settings))

    smoke = subparsers.add_parser("smoke", help="Run two deterministic offline fixture cases")
    smoke.set_defaults(func=lambda args, settings: cmd_smoke(settings))

    doctor = subparsers.add_parser("doctor", help="Check corpus and effective configuration")
    doctor.set_defaults(func=lambda args, settings: cmd_doctor(settings))

    ui = subparsers.add_parser("ui", help="Start the local web interface")
    ui.add_argument("--host", default="127.0.0.1", help="Interface to bind (default: localhost only)")
    ui.add_argument("--port", type=int, default=8501, help="HTTP port (default: 8501)")
    ui.set_defaults(func=lambda args, settings: serve(settings, args.host, args.port))

    args = parser.parse_args(argv)
    settings = Settings.from_env()
    return args.func(args, settings)


if __name__ == "__main__":
    sys.exit(main())
