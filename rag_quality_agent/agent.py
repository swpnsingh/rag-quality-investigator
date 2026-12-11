"""Bounded research workflow with source-membership citation validation."""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass, field
from typing import Any

from .config import Settings
from .models import Model, ModelError, ToolCall, hit_payload
from .retriever import Hit
from .tracing import LangfuseTracer, LocalTracer

ANSWERED = "answered"
ESCALATED = "escalated"
_REFERENCE = re.compile(r"\[\[([^\]]+)\]\]")
_CASE_CONTEXT = re.compile(
    r"\b(?:i|we|my|our|company(?:'s)?|team(?:'s)?|production|deployment|"
    r"this (?:retrieval )?setup|this system|for (?:my|our|us))\b",
    re.IGNORECASE,
)
_OPERATIONAL_TOPIC = re.compile(
    r"\b(?:chunk(?:ing)?(?: size)?|retrieval(?: setup| configuration)?|"
    r"latency|hardware|budget|cost|throughput|deployment|production|"
    r"corpus|dataset|support documentation)\b",
    re.IGNORECASE,
)
_DECISION_INTENT = re.compile(
    r"\b(?:should|recommend(?:ation)?|optimal|best|will|can|would|could|"
    r"meet|fit|satisfy|handle|support)\b",
    re.IGNORECASE,
)


@dataclass(frozen=True)
class Citation:
    chunk_id: str
    source_id: str
    title: str
    url: str
    page: int
    text: str


@dataclass
class AgentResult:
    query: str
    outcome: str
    stop_reason: str
    steps: int
    answer: str | None = None
    citations: list[Citation] = field(default_factory=list)
    invalid_citations: list[str] = field(default_factory=list)
    escalation: dict[str, str] | None = None
    retrieved: list[str] = field(default_factory=list)
    model: str = ""
    trace_id: str | None = None
    trace_url: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def run_agent(
    query: str,
    model: Model,
    retriever,
    settings: Settings,
    tracer: LocalTracer | LangfuseTracer,
) -> AgentResult:
    result = AgentResult(
        query=query,
        outcome=ESCALATED,
        stop_reason="step_limit",
        steps=0,
        model=model.name,
    )
    history: list[dict[str, Any]] = [{"role": "user", "content": query}]
    retrieved: dict[str, Hit] = {}

    with tracer.observe(
        "rag_research_agent",
        kind="agent",
        query=query,
        retriever=retriever.name,
        model=model.name,
    ) as root:
        escalation = case_specific_escalation(query)
        if escalation is not None:
            result.stop_reason = "case_specific_evidence_required"
            result.escalation = escalation
        else:
            for step in range(1, settings.max_steps + 1):
                result.steps = step
                with tracer.observe(
                    "agent.decide",
                    kind="generation",
                    step=step,
                    history=history,
                ) as fields:
                    try:
                        call = model.decide(history, fields)
                    except ModelError as error:
                        fields["error"] = str(error)
                        result.stop_reason = "model_error"
                        result.escalation = {
                            "reason": "The answer model could not complete the research step.",
                            "missing_information": "Retry later or ask a researcher to review the question.",
                        }
                        break
                    fields["action"] = call.name
                    fields["arguments"] = call.arguments

                if call.name == "search_knowledge_base":
                    _search(call, history, retrieved, retriever, settings, tracer)
                elif call.name == "answer":
                    _answer(call, retrieved, result, tracer)
                    break
                elif call.name == "escalate":
                    _escalate(call, result, tracer)
                    break
                else:
                    history.extend(
                        [
                            {
                                "type": "function_call",
                                "call_id": call.call_id,
                                "name": call.name,
                                "arguments": "{}",
                            },
                            {
                                "type": "function_call_output",
                                "call_id": call.call_id,
                                "output": '{"error":"Unsupported action."}',
                            },
                        ]
                    )
            else:
                result.escalation = {
                    "reason": f"The research agent reached its {settings.max_steps}-step limit.",
                    "missing_information": "A researcher should review the question and available evidence.",
                }

        result.retrieved = list(retrieved)
        root.update(
            outcome=result.outcome,
            stop_reason=result.stop_reason,
            answer=result.answer,
            citations=[asdict(citation) for citation in result.citations],
            escalation=result.escalation,
            retrieved=result.retrieved,
            steps=result.steps,
        )

    tracer.flush()
    result.trace_id = tracer.trace_id
    result.trace_url = tracer.trace_url()
    return result


def case_specific_escalation(query: str) -> dict[str, str] | None:
    if not (
        _CASE_CONTEXT.search(query)
        and _OPERATIONAL_TOPIC.search(query)
        and _DECISION_INTENT.search(query)
    ):
        return None
    return {
        "reason": (
            "The approved papers do not establish a recommendation or performance "
            "prediction for a specific corpus or deployment."
        ),
        "missing_information": (
            "Representative documents, questions, target hardware, and deployment "
            "requirements for a system-specific evaluation."
        ),
    }


def _search(call: ToolCall, history, retrieved, retriever, settings, tracer) -> None:
    query = str(call.arguments.get("query", "")).strip()
    if not query:
        query = history[0]["content"]
    with tracer.observe(
        "retrieval.search",
        kind="retriever",
        query=query,
        top_k=settings.top_k,
    ) as fields:
        hits = retriever.search(query, settings.top_k)
        for hit in hits:
            retrieved.setdefault(hit.chunk.chunk_id, hit)
        payload = [hit_payload(hit) for hit in hits]
        fields["hits"] = payload
    history.extend(
        [
            {
                "type": "function_call",
                "call_id": call.call_id,
                "name": call.name,
                "arguments": json.dumps(call.arguments),
            },
            {
                "type": "function_call_output",
                "call_id": call.call_id,
                "output": json.dumps({"results": payload}),
            },
        ]
    )


def _answer(call: ToolCall, retrieved: dict[str, Hit], result: AgentResult, tracer) -> None:
    with tracer.observe("synthesis.answer") as fields:
        cited = [str(value) for value in call.arguments.get("citations", [])]
        valid = list(dict.fromkeys(value for value in cited if value in retrieved))
        text = str(call.arguments.get("text", "")).strip()
        inline = _REFERENCE.findall(text)
        invalid = [
            value
            for value in dict.fromkeys([*cited, *inline])
            if value not in retrieved or (value in inline and value not in valid)
        ]
        result.invalid_citations = invalid
        if not valid or invalid:
            result.stop_reason = "unsupported_citation"
            result.escalation = {
                "reason": "The proposed answer had missing or unsupported citations, so it was withheld.",
                "missing_information": "A supporting passage in one of the approved papers.",
            }
            fields.update(outcome=result.outcome, invalid_citations=invalid)
            return
        result.outcome = ANSWERED
        result.stop_reason = "answered"
        result.answer = text
        result.citations = [
            Citation(
                chunk_id=chunk_id,
                source_id=retrieved[chunk_id].chunk.source_id,
                title=retrieved[chunk_id].chunk.title,
                url=retrieved[chunk_id].chunk.url,
                page=retrieved[chunk_id].chunk.page,
                text=retrieved[chunk_id].chunk.text,
            )
            for chunk_id in valid
        ]
        fields.update(
            outcome=result.outcome,
            answer=result.answer,
            citations=[asdict(citation) for citation in result.citations],
            invalid_citations=invalid,
        )


def _escalate(call: ToolCall, result: AgentResult, tracer) -> None:
    with tracer.observe("synthesis.escalate") as fields:
        result.outcome = ESCALATED
        result.stop_reason = "escalated"
        result.escalation = {
            "reason": str(call.arguments.get("reason", "")).strip()
            or "The approved papers do not establish an answer.",
            "missing_information": str(call.arguments.get("missing_information", "")).strip(),
        }
        fields.update(outcome=result.outcome, escalation=result.escalation)


def format_answer(result: AgentResult) -> str:
    if result.outcome != ANSWERED:
        if not result.escalation:
            return "Escalation recommended."
        return (
            "Escalation recommended.\n"
            f"  Reason: {result.escalation['reason']}\n"
            f"  Missing: {result.escalation['missing_information']}"
        )
    references = {citation.chunk_id: citation for citation in result.citations}

    def render_reference(match: re.Match[str]) -> str:
        citation = references.get(match.group(1))
        if citation is None:
            return "[unsupported citation]"
        return f"[{citation.title}, PDF p. {citation.page}]"

    answer = _REFERENCE.sub(render_reference, result.answer or "")
    sources = "\n".join(
        f"  - {citation.title}, PDF p. {citation.page} ({citation.url}; {citation.source_id})"
        for citation in result.citations
    )
    return f"{answer}\n\nSources:\n{sources}"
