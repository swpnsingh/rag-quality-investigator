import json
from types import SimpleNamespace

from rag_quality_agent.agent import AgentResult, ANSWERED, Citation
from rag_quality_agent.judge import OpenAIJudge


class StubClient:
    def __init__(self, verdict):
        self.responses = self
        self.verdict = verdict

    def create(self, **kwargs):
        return SimpleNamespace(
            output=[
                SimpleNamespace(
                    type="function_call",
                    name="verdict",
                    arguments=json.dumps(self.verdict),
                )
            ]
        )


def _result() -> AgentResult:
    return AgentResult(
        query="What architecture does DPR use?",
        outcome=ANSWERED,
        stop_reason="answered",
        steps=2,
        answer="DPR uses a dual-encoder architecture.",
        citations=[
            Citation(
                chunk_id="dpr-p0002-c0001",
                source_id="dense-passage-retrieval",
                title="Dense Passage Retrieval",
                url="https://example.test/dpr",
                page=2,
                text="DPR uses a dual-encoder architecture.",
            )
        ],
    )


def _verdict(quote: str) -> dict:
    return {
        "correct": True,
        "rationale": "The answer matches the reference finding.",
        "claims": [
            {
                "claim": "DPR uses a dual-encoder architecture.",
                "supported": True,
                "evidence": [{"chunk_id": "dpr-p0002-c0001", "quote": quote}],
            }
        ],
    }


def _metrics(quote: str) -> dict[str, int]:
    judge = OpenAIJudge(StubClient(_verdict(quote)), "stub")
    rows = judge.evaluate(
        {
            "query": "What architecture does DPR use?",
            "expected_outcome": ANSWERED,
            "expected_findings": ["DPR uses a dual-encoder architecture."],
        },
        _result(),
    )
    return {row["metric"]: row["value"] for row in rows}


def test_judge_requires_verbatim_evidence_from_a_cited_passage():
    assert _metrics("DPR uses a dual-encoder architecture.") == {
        "answer_correct": 1,
        "factual_correct": 1,
        "citation_support": 1,
    }


def test_judge_rejects_a_quote_not_present_in_the_cited_passage():
    assert _metrics("DPR uses a cross-encoder architecture.") == {
        "answer_correct": 0,
        "factual_correct": 1,
        "citation_support": 0,
    }
