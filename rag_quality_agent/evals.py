"""Small labelled evaluation set and deterministic offline smoke fixtures."""

from __future__ import annotations

import csv
import json
from math import ceil
from pathlib import Path
from statistics import mean
from typing import Any

from .agent import ANSWERED, AgentResult, run_agent
from .baseline import run_vanilla_rag
from .config import ROOT, Settings
from .corpus import Chunk
from .models import ComparisonModel, Model, ToolCall
from .retriever import Hit
from .tracing import LocalTracer, build_tracer

CASES_PATH = ROOT / "evals" / "cases.jsonl"
BENCHMARK_CASES_PATH = ROOT / "evals" / "benchmark_cases.jsonl"
SMOKE_PATH = ROOT / "evals" / "smoke_fixtures.json"


def load_cases(path: Path = CASES_PATH) -> list[dict[str, Any]]:
    return [
        json.loads(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _row(metric: str, value: bool | None) -> dict[str, Any]:
    if value is None:
        return {"metric": metric, "value": "", "status": "not_applicable"}
    return {
        "metric": metric,
        "value": int(value),
        "status": "checked",
    }


def score_case(case: dict[str, Any], result: AgentResult) -> list[dict[str, Any]]:
    expected_sources = set(case.get("expected_sources", []))
    cited_sources = {citation.source_id for citation in result.citations}
    retrieved_sources = {
        source_id
        for source_id in expected_sources
        if any(chunk_id.startswith(source_id + "-") for chunk_id in result.retrieved)
    }
    return [
        _row("outcome_correct", result.outcome == case["expected_outcome"]),
        _row(
            "citation_validity",
            bool(result.citations) and not result.invalid_citations if result.outcome == ANSWERED else None,
        ),
        _row("expected_source_cited", bool(expected_sources & cited_sources) if expected_sources else None),
        _row("retrieval_recall", bool(expected_sources & retrieved_sources) if expected_sources else None),
        _row(
            "escalation_appropriate",
            result.outcome == "escalated" if case["expected_outcome"] == "escalated" else None,
        ),
    ]


def summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    metrics: dict[str, dict[str, Any]] = {}
    for row in rows:
        entry = metrics.setdefault(row["metric"], {"checked": 0, "passed": 0, "unavailable": 0})
        if row["status"] == "checked":
            entry["checked"] += 1
            entry["passed"] += int(row["value"])
        elif row["status"] == "unavailable":
            entry["unavailable"] += 1
    for entry in metrics.values():
        entry["pass_rate"] = entry["passed"] / entry["checked"] if entry["checked"] else None
    return metrics


class FixtureRetriever:
    name = "fixed-smoke-fixtures"

    def __init__(self, hits: list[dict[str, Any]]) -> None:
        self.hits = [
            Hit(
                chunk=Chunk(
                    chunk_id=hit["chunk_id"],
                    source_id=hit["source_id"],
                    title=hit["title"],
                    url=hit["url"],
                    page=hit["page"],
                    text=hit["text"],
                ),
                rrf_score=1.0,
            )
            for hit in hits
        ]

    def search(self, query: str, top_k: int) -> list[Hit]:
        return self.hits[:top_k]


class FixtureModel:
    name = "fixed-smoke-fixtures"

    def __init__(self, calls: list[dict[str, Any]]) -> None:
        self.calls = list(calls)

    def decide(self, history: list[dict[str, Any]], trace_fields: dict[str, Any]) -> ToolCall:
        if not self.calls:
            from .models import ModelError

            raise ModelError("Smoke fixture has no remaining model call.")
        call = self.calls.pop(0)
        return ToolCall(call["name"], call["arguments"], call["call_id"])


def run_smoke(settings: Settings) -> list[tuple[dict[str, Any], AgentResult]]:
    fixture = json.loads(SMOKE_PATH.read_text(encoding="utf-8"))
    results = []
    for case in fixture["cases"]:
        tracer = LocalTracer()
        result = run_agent(
            case["query"],
            FixtureModel(case["model_calls"]),
            FixtureRetriever(case["hits"]),
            settings,
            tracer,
        )
        rows = score_case(case, result)
        if result.outcome != case["expected_outcome"]:
            raise AssertionError(f"{case['case_id']}: expected {case['expected_outcome']}, got {result.outcome}")
        if case.get("expected_chunk_id") and case["expected_chunk_id"] not in result.retrieved:
            raise AssertionError(f"{case['case_id']}: expected passage was not returned by the fixture.")
        if any(row["status"] == "checked" and not row["value"] for row in rows):
            raise AssertionError(f"{case['case_id']}: one or more deterministic smoke checks failed.")
        results.append((case, result))
    return results


def run_evaluation(
    settings: Settings,
    retriever,
    model: Model,
    output_dir: Path,
    judge=None,
) -> dict[str, Any]:
    rows = []
    results = []
    cases = load_cases()
    for case in cases:
        tracer = build_tracer()
        result = run_agent(case["query"], model, retriever, settings, tracer)
        case_rows = score_case(case, result)
        if judge is not None:
            case_rows.extend(judge.evaluate(case, result))
        rows.extend(
            {
                "case_id": case["case_id"],
                "family": case["family"],
                **row,
            }
            for row in case_rows
        )
        results.append({"case": case, "result": result.to_dict(), "trace": tracer.to_dict()})

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=["case_id", "family", "metric", "value", "status", "rationale", "reason"],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    (output_dir / "raw-runs.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    summary = {
        "cases": len(cases),
        "model": model.name,
        "metrics": summarize(rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def _trace_performance(trace: dict[str, Any]) -> dict[str, float | int]:
    spans = trace.get("spans", [])
    root = next((span for span in spans if span.get("parent_id") is None), {})
    generations = [span for span in spans if span.get("kind") == "generation"]
    input_tokens = sum(
        int(span.get("output", {}).get("input_tokens", 0) or 0)
        for span in generations
    )
    output_tokens = sum(
        int(span.get("output", {}).get("output_tokens", 0) or 0)
        for span in generations
    )
    return {
        "latency_ms": float(root.get("duration_ms", 0.0) or 0.0),
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
    }


def _performance_summary(rows: list[dict[str, Any]]) -> dict[str, Any]:
    latencies = sorted(float(row["latency_ms"]) for row in rows)
    input_tokens = sum(int(row["input_tokens"]) for row in rows)
    output_tokens = sum(int(row["output_tokens"]) for row in rows)
    p95_index = ceil(0.95 * len(latencies)) - 1
    return {
        "cases": len(rows),
        "mean_latency_ms": round(mean(latencies), 2) if latencies else None,
        "p95_latency_ms": round(latencies[p95_index], 2) if latencies else None,
        "input_tokens": input_tokens,
        "output_tokens": output_tokens,
        "total_tokens": input_tokens + output_tokens,
    }


def _paired_comparison(rows: list[dict[str, Any]]) -> dict[str, Any]:
    by_case: dict[tuple[str, str, str], dict[str, Any]] = {
        (row["approach"], row["case_id"], row["metric"]): row for row in rows
    }
    metrics = sorted({row["metric"] for row in rows})
    comparison = {}
    for metric in metrics:
        pairs = [
            (
                by_case.get(("agent", case_id, metric)),
                by_case.get(("vanilla_rag", case_id, metric)),
            )
            for case_id in {row["case_id"] for row in rows}
        ]
        checked = [
            (agent, vanilla)
            for agent, vanilla in pairs
            if agent is not None
            and vanilla is not None
            and agent["status"] == "checked"
            and vanilla["status"] == "checked"
        ]
        agent_passed = sum(int(agent["value"]) for agent, _ in checked)
        vanilla_passed = sum(int(vanilla["value"]) for _, vanilla in checked)
        comparison[metric] = {
            "paired_cases": len(checked),
            "agent_passed": agent_passed,
            "vanilla_rag_passed": vanilla_passed,
            "delta_percentage_points": (
                round((agent_passed - vanilla_passed) / len(checked) * 100, 1)
                if checked
                else None
            ),
        }
    return comparison


def run_comparison(
    settings: Settings,
    retriever,
    model: ComparisonModel,
    output_dir: Path,
    judge=None,
    cases_path: Path = BENCHMARK_CASES_PATH,
    tracer_factory=build_tracer,
) -> dict[str, Any]:
    cases = load_cases(cases_path)
    if not cases:
        raise ValueError(f"Benchmark case file is empty: {cases_path}")

    rows = []
    performance_rows = []
    raw_runs = []
    for index, case in enumerate(cases):
        run_order = (
            [("vanilla_rag", run_vanilla_rag), ("agent", run_agent)]
            if index % 2 == 0
            else [("agent", run_agent), ("vanilla_rag", run_vanilla_rag)]
        )
        case_runs = {}
        for approach, runner in run_order:
            tracer = tracer_factory()
            result = runner(case["query"], model, retriever, settings, tracer)
            trace = tracer.to_dict()
            case_rows = score_case(case, result)
            if judge is not None:
                case_rows.extend(judge.evaluate(case, result))
            rows.extend(
                {
                    "case_id": case["case_id"],
                    "approach": approach,
                    "family": case["family"],
                    **row,
                }
                for row in case_rows
            )
            performance_rows.append(
                {
                    "case_id": case["case_id"],
                    "approach": approach,
                    **_trace_performance(trace),
                }
            )
            case_runs[approach] = {"result": result.to_dict(), "trace": trace}
        raw_runs.append({"case": case, "runs": case_runs})

    output_dir.mkdir(parents=True, exist_ok=True)
    with (output_dir / "results.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "approach",
                "family",
                "metric",
                "value",
                "status",
                "rationale",
                "reason",
            ],
            extrasaction="ignore",
        )
        writer.writeheader()
        writer.writerows(rows)
    with (output_dir / "performance.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(
            handle,
            fieldnames=[
                "case_id",
                "approach",
                "latency_ms",
                "input_tokens",
                "output_tokens",
            ],
        )
        writer.writeheader()
        writer.writerows(performance_rows)
    (output_dir / "raw-runs.json").write_text(json.dumps(raw_runs, indent=2), encoding="utf-8")

    approaches = {}
    for approach in ("vanilla_rag", "agent"):
        approach_rows = [row for row in rows if row["approach"] == approach]
        approach_performance = [row for row in performance_rows if row["approach"] == approach]
        approaches[approach] = {
            "metrics": summarize(approach_rows),
            "performance": _performance_summary(approach_performance),
        }
    summary = {
        "cases": len(cases),
        "model": model.name,
        "judge_enabled": judge is not None,
        "approaches": approaches,
        "paired_comparison": _paired_comparison(rows),
    }
    (output_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary
