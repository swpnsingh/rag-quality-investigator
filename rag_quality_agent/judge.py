"""Optional LLM judge for answer correctness against expected findings and cited evidence."""

from __future__ import annotations

import json
import re

from openai import APIError, OpenAI

from .agent import ANSWERED, AgentResult

_INSTRUCTIONS = """Evaluate the answer using only the supplied question, reference findings, and cited
passages. The papers describe research findings, not universal guarantees for another system.
Set correct=true only when the answer accurately covers the reference findings and makes no material
unsupported or false claims.

List every factual or interpretive claim from the answer in claims. Split compound statements into
atomic claims. For each claim, set supported=true only if a supplied cited passage directly supports
it; do not rely on general knowledge or uncited passages. For every supported claim, provide at least
one short, exact verbatim quote from a cited passage and its chunk_id. If no cited passage supports
the claim, set supported=false and provide no evidence quote."""
_TOOL = {
    "type": "function",
    "name": "verdict",
    "description": "Record an answer verdict and claim-level support with exact evidence quotes.",
    "strict": True,
    "parameters": {
        "type": "object",
        "properties": {
            "correct": {"type": "boolean"},
            "rationale": {"type": "string"},
            "claims": {
                "type": "array",
                "items": {
                    "type": "object",
                    "properties": {
                        "claim": {"type": "string"},
                        "supported": {"type": "boolean"},
                        "evidence": {
                            "type": "array",
                            "items": {
                                "type": "object",
                                "properties": {
                                    "chunk_id": {"type": "string"},
                                    "quote": {"type": "string"},
                                },
                                "required": ["chunk_id", "quote"],
                                "additionalProperties": False,
                            },
                        },
                    },
                    "required": ["claim", "supported", "evidence"],
                    "additionalProperties": False,
                },
            },
        },
        "required": ["correct", "rationale", "claims"],
        "additionalProperties": False,
    },
}


def _normalize_quote(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


def _claims_are_supported(claims: list[dict], passages: list[dict]) -> bool:
    passages_by_id = {passage["chunk_id"]: passage["text"] for passage in passages}
    if not claims:
        return False
    for claim in claims:
        if not claim["supported"] or not claim["evidence"]:
            return False
        if not any(
            evidence["chunk_id"] in passages_by_id
            and _normalize_quote(evidence["quote"])
            and _normalize_quote(evidence["quote"]) in _normalize_quote(
                passages_by_id[evidence["chunk_id"]]
            )
            for evidence in claim["evidence"]
        ):
            return False
    return True


class OpenAIJudge:
    def __init__(self, client: OpenAI, model: str) -> None:
        self.client = client
        self.model = model

    def evaluate(self, case: dict, result: AgentResult) -> list[dict]:
        if result.outcome != ANSWERED:
            return [
                {"metric": metric, "status": "not_applicable", "value": ""}
                for metric in ("answer_correct", "factual_correct", "citation_support")
            ]
        passages = [
            {
                "chunk_id": hit.chunk_id,
                "title": hit.title,
                "page": hit.page,
                "text": hit.text,
            }
            for hit in result.citations
        ]
        prompt = json.dumps(
            {
                "question": case["query"],
                "expected_outcome": case["expected_outcome"],
                "reference_findings": case.get("expected_findings", []),
                "answer": result.answer,
                "cited_passages": passages,
            },
            ensure_ascii=False,
        )
        try:
            response = self.client.responses.create(
                model=self.model,
                instructions=_INSTRUCTIONS,
                input=prompt,
                tools=[_TOOL],
                tool_choice="required",
                max_output_tokens=900,
                store=False,
            )
        except APIError as error:
            return [
                {
                    "metric": metric,
                    "status": "unavailable",
                    "value": "",
                    "reason": type(error).__name__,
                }
                for metric in ("answer_correct", "factual_correct", "citation_support")
            ]
        for item in response.output:
            if item.type == "function_call" and item.name == "verdict":
                verdict = json.loads(item.arguments)
                citation_support = _claims_are_supported(verdict["claims"], passages)
                factual_correct = bool(verdict["correct"])
                return [
                    {
                        "metric": "answer_correct",
                        "status": "checked",
                        "value": int(factual_correct and citation_support),
                        "rationale": verdict["rationale"],
                    },
                    {
                        "metric": "factual_correct",
                        "status": "checked",
                        "value": int(factual_correct),
                        "rationale": verdict["rationale"],
                    },
                    {
                        "metric": "citation_support",
                        "status": "checked",
                        "value": int(citation_support),
                        "rationale": (
                            "Every claim has a judge-identified verbatim quote in a cited passage."
                            if citation_support
                            else "At least one claim lacked judge-identified verbatim support in its cited passages."
                        ),
                    },
                ]
        return [
            {
                "metric": metric,
                "status": "unavailable",
                "value": "",
                "reason": "missing_verdict",
            }
            for metric in ("answer_correct", "factual_correct", "citation_support")
        ]
