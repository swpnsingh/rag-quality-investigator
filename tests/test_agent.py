import pytest

from rag_quality_agent.agent import ANSWERED, ESCALATED, format_answer, run_agent
from rag_quality_agent.baseline import run_vanilla_rag
from rag_quality_agent.config import Settings
from rag_quality_agent.corpus import Chunk
from rag_quality_agent.models import ToolCall
from rag_quality_agent.retriever import Hit
from rag_quality_agent.tracing import LocalTracer


class StubRetriever:
    name = "test"

    def __init__(self, hits):
        self.hits = hits

    def search(self, query, top_k):
        return self.hits[:top_k]


class StubModel:
    name = "stub"

    def __init__(self, *calls):
        self.calls = list(calls)

    def decide(self, history, trace_fields):
        return self.calls.pop(0)


class OneShotStubModel:
    name = "stub"

    def __init__(self, call):
        self.call = call
        self.calls = 0

    def decide_once(self, query, hits, trace_fields):
        self.calls += 1
        return self.call


def test_answer_requires_retrieved_citation_and_displays_pdf_page():
    chunk = Chunk(
        "lost-in-the-middle-p0007-c0001",
        "lost-in-the-middle",
        "Lost in the Middle",
        "https://example.test/paper",
        7,
        "Evidence about position in long contexts.",
    )
    model = StubModel(
        ToolCall("search_knowledge_base", {"query": "position"}, "search-1"),
        ToolCall(
            "answer",
            {
                "text": "Position may matter [[lost-in-the-middle-p0007-c0001]].",
                "citations": [chunk.chunk_id],
            },
            "answer-1",
        ),
    )
    tracer = LocalTracer()

    result = run_agent(
        "Could position matter?",
        model,
        StubRetriever([Hit(chunk, 1.0)]),
        Settings(max_steps=3),
        tracer,
    )

    assert result.outcome == ANSWERED
    assert result.citations[0].page == 7
    assert "[Lost in the Middle, PDF p. 7]" in format_answer(result)
    assert tracer.spans[0].kind == "agent"
    assert tracer.spans[0].output["outcome"] == ANSWERED


def test_answer_without_retrieved_citation_escalates():
    model = StubModel(
        ToolCall("search_knowledge_base", {"query": "chunk size"}, "search-1"),
        ToolCall("answer", {"text": "Use 200 tokens.", "citations": ["invented-page"]}, "answer-1"),
    )

    result = run_agent(
        "Give me an answer without any citations.",
        model,
        StubRetriever([]),
        Settings(max_steps=3),
        LocalTracer(),
    )

    assert result.outcome == ESCALATED
    assert result.stop_reason == "unsupported_citation"
    assert result.invalid_citations == ["invented-page"]


def test_inline_reference_must_match_a_cited_retrieved_chunk():
    chunk = Chunk(
        "lost-in-the-middle-p0007-c0001",
        "lost-in-the-middle",
        "Lost in the Middle",
        "https://example.test/paper",
        7,
        "Evidence about position in long contexts.",
    )
    model = StubModel(
        ToolCall("search_knowledge_base", {"query": "position"}, "search-1"),
        ToolCall(
            "answer",
            {
                "text": "The study found a position effect [[invented-page]].",
                "citations": [chunk.chunk_id],
            },
            "answer-1",
        ),
    )

    result = run_agent(
        "Could position matter?",
        model,
        StubRetriever([Hit(chunk, 1.0)]),
        Settings(max_steps=3),
        LocalTracer(),
    )

    assert result.outcome == ESCALATED
    assert result.stop_reason == "unsupported_citation"
    assert result.invalid_citations == ["invented-page"]


def test_unknown_evidence_is_escalated():
    model = StubModel(
        ToolCall("search_knowledge_base", {"query": "company setup"}, "search-1"),
        ToolCall(
            "escalate",
            {
                "reason": "The studies do not establish this.",
                "missing_information": "A representative corpus and evaluation.",
            },
            "escalate-1",
        ),
    )

    result = run_agent(
        "What caused the issue in my RAG system?",
        model,
        StubRetriever([]),
        Settings(max_steps=3),
        LocalTracer(),
    )

    assert result.outcome == ESCALATED
    assert result.escalation["missing_information"]
    assert result.stop_reason == "escalated"


@pytest.mark.parametrize(
    "query",
    [
        "What chunk size should I use for my company's support documentation?",
        "Will this retrieval setup meet our production latency and hardware budget?",
    ],
)
def test_case_specific_recommendations_escalate_before_answer_model(query):
    model = StubModel(
        ToolCall(
            "answer",
            {"text": "The papers support this recommendation.", "citations": []},
            "answer-1",
        )
    )

    result = run_agent(
        query,
        model,
        StubRetriever([]),
        Settings(max_steps=3),
        LocalTracer(),
    )

    assert result.outcome == ESCALATED
    assert result.stop_reason == "case_specific_evidence_required"
    assert result.steps == 0
    assert len(model.calls) == 1


def test_factual_question_about_paper_configuration_is_not_preemptively_escalated():
    model = StubModel(
        ToolCall("search_knowledge_base", {"query": "DPR passage size"}, "search-1"),
        ToolCall(
            "answer",
            {"text": "The paper used fixed-size passages [[dpr-p0001-c0001]].", "citations": ["dpr-p0001-c0001"]},
            "answer-1",
        ),
    )
    chunk = Chunk(
        "dpr-p0001-c0001",
        "dense-passage-retrieval",
        "Dense Passage Retrieval",
        "https://example.test/dpr",
        1,
        "The paper describes its passage construction.",
    )

    result = run_agent(
        "What passage size did the DPR paper use?",
        model,
        StubRetriever([Hit(chunk, 1.0)]),
        Settings(max_steps=3),
        LocalTracer(),
    )

    assert result.outcome == ANSWERED


def test_vanilla_rag_retrieves_once_and_validates_its_citation():
    chunk = Chunk(
        "lost-in-the-middle-p0007-c0001",
        "lost-in-the-middle",
        "Lost in the Middle",
        "https://example.test/paper",
        7,
        "Evidence about position in long contexts.",
    )
    retriever = StubRetriever([Hit(chunk, 1.0)])
    model = OneShotStubModel(
        ToolCall(
            "answer",
            {
                "text": "Position can matter [[lost-in-the-middle-p0007-c0001]].",
                "citations": [chunk.chunk_id],
            },
            "answer-1",
        )
    )

    result = run_vanilla_rag(
        "Could position matter?",
        model,
        retriever,
        Settings(max_steps=3),
        LocalTracer(),
    )

    assert result.outcome == ANSWERED
    assert result.citations[0].page == 7
    assert result.steps == 1
    assert model.calls == 1


def test_vanilla_rag_shares_case_specific_escalation_policy():
    model = OneShotStubModel(
        ToolCall("answer", {"text": "Unsupported.", "citations": []}, "answer-1")
    )

    result = run_vanilla_rag(
        "What chunk size should I use for my company's support documentation?",
        model,
        StubRetriever([]),
        Settings(max_steps=3),
        LocalTracer(),
    )

    assert result.outcome == ESCALATED
    assert result.stop_reason == "case_specific_evidence_required"
    assert result.steps == 0
    assert model.calls == 0
