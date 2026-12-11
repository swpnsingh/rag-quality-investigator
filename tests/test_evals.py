import json

from rag_quality_agent.config import Settings
from rag_quality_agent.evals import BENCHMARK_CASES_PATH, load_cases, run_comparison, run_smoke, score_case
from rag_quality_agent.agent import AgentResult, ANSWERED, ESCALATED, case_specific_escalation
from rag_quality_agent.corpus import Chunk
from rag_quality_agent.models import ToolCall
from rag_quality_agent.retriever import Hit
from rag_quality_agent.tracing import LocalTracer


class ComparisonStubModel:
    name = "stub"

    def __init__(self):
        self.calls = [
            ToolCall("search_knowledge_base", {"query": "position"}, "search-1"),
            ToolCall(
                "answer",
                {
                    "text": "The paper reports a position effect [[lost-in-the-middle-p0007-c0001]].",
                    "citations": ["lost-in-the-middle-p0007-c0001"],
                },
                "answer-1",
            ),
        ]

    def decide(self, history, trace_fields):
        return self.calls.pop(0)

    def decide_once(self, query, hits, trace_fields):
        return ToolCall(
            "answer",
            {
                "text": "The paper reports a position effect [[lost-in-the-middle-p0007-c0001]].",
                "citations": ["lost-in-the-middle-p0007-c0001"],
            },
            "baseline-answer-1",
        )


class ComparisonStubRetriever:
    name = "test"

    def __init__(self):
        self.hit = Hit(
            Chunk(
                "lost-in-the-middle-p0007-c0001",
                "lost-in-the-middle",
                "Lost in the Middle",
                "https://example.test/paper",
                7,
                "Evidence about position in long contexts.",
            ),
            1.0,
        )

    def search(self, query, top_k):
        return [self.hit]


def test_smoke_fixtures_cover_answer_and_escalation():
    results = run_smoke(Settings())

    assert len(results) == 2
    assert [result.outcome for _, result in results] == [ANSWERED, ESCALATED]


def test_authored_evaluation_has_answerable_and_unanswerable_cases():
    cases = load_cases()

    assert len(cases) >= 4
    assert {case["expected_outcome"] for case in cases} == {ANSWERED, ESCALATED}


def test_paired_benchmark_has_balanced_cases_and_policy_escalations():
    cases = load_cases(BENCHMARK_CASES_PATH)
    answers = [case for case in cases if case["expected_outcome"] == ANSWERED]
    escalations = [case for case in cases if case["expected_outcome"] == ESCALATED]

    assert len(cases) == 20
    assert len(answers) == len(escalations) == 10
    assert all(case_specific_escalation(case["query"]) for case in escalations)


def test_eval_records_retrieval_citation_and_escalation_metrics():
    case = {
        "expected_outcome": ESCALATED,
        "expected_sources": [],
    }
    result = AgentResult(
        query="unknown",
        outcome=ESCALATED,
        stop_reason="escalated",
        steps=2,
    )

    rows = {row["metric"]: row for row in score_case(case, result)}

    assert rows["outcome_correct"]["value"] == 1
    assert rows["escalation_appropriate"]["value"] == 1
    assert rows["expected_source_cited"]["status"] == "not_applicable"


def test_comparison_runs_both_approaches_and_writes_paired_artifacts(tmp_path):
    cases = [
        {
            "case_id": "answerable",
            "family": "test",
            "query": "Could the passage position matter?",
            "expected_outcome": ANSWERED,
            "expected_sources": ["lost-in-the-middle"],
            "expected_findings": ["The paper reports a position effect."],
        },
        {
            "case_id": "unsupported",
            "family": "test",
            "query": "What chunk size should I use for my company's support documentation?",
            "expected_outcome": ESCALATED,
            "expected_sources": [],
            "expected_findings": ["The papers do not determine the answer."],
        },
    ]
    cases_path = tmp_path / "cases.jsonl"
    cases_path.write_text(
        "\n".join(json.dumps(case) for case in cases),
        encoding="utf-8",
    )
    output_dir = tmp_path / "benchmark"

    summary = run_comparison(
        Settings(max_steps=3),
        ComparisonStubRetriever(),
        ComparisonStubModel(),
        output_dir,
        cases_path=cases_path,
        tracer_factory=LocalTracer,
    )

    assert summary["cases"] == 2
    assert summary["approaches"]["agent"]["metrics"]["outcome_correct"]["pass_rate"] == 1.0
    assert summary["approaches"]["vanilla_rag"]["metrics"]["outcome_correct"]["pass_rate"] == 1.0
    assert summary["paired_comparison"]["outcome_correct"]["delta_percentage_points"] == 0.0
    assert (output_dir / "results.csv").is_file()
    assert (output_dir / "performance.csv").is_file()
    assert (output_dir / "raw-runs.json").is_file()
    assert (output_dir / "summary.json").is_file()
