"""Single-pass hybrid RAG baseline used for paired comparisons."""

from __future__ import annotations

from dataclasses import asdict

from .agent import AgentResult, ESCALATED, _answer, _escalate, case_specific_escalation
from .config import Settings
from .models import ComparisonModel, ModelError, hit_payload
from .tracing import LangfuseTracer, LocalTracer


def run_vanilla_rag(
    query: str,
    model: ComparisonModel,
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
    retrieved = {}

    with tracer.observe(
        "vanilla_rag_baseline",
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
            with tracer.observe(
                "retrieval.search",
                kind="retriever",
                query=query,
                top_k=settings.top_k,
            ) as fields:
                hits = retriever.search(query, settings.top_k)
                retrieved = {hit.chunk.chunk_id: hit for hit in hits}
                fields["hits"] = [hit_payload(hit) for hit in hits]

            result.retrieved = list(retrieved)
            result.steps = 1
            with tracer.observe(
                "baseline.generate",
                kind="generation",
                query=query,
                retrieved=[hit_payload(hit) for hit in retrieved.values()],
            ) as fields:
                try:
                    call = model.decide_once(query, list(retrieved.values()), fields)
                except ModelError as error:
                    fields["error"] = str(error)
                    result.stop_reason = "model_error"
                    result.escalation = {
                        "reason": "The answer model could not complete the research step.",
                        "missing_information": "Retry later or ask a researcher to review the question.",
                    }
                else:
                    fields["action"] = call.name
                    fields["arguments"] = call.arguments
                    if call.name == "answer":
                        _answer(call, retrieved, result, tracer)
                    elif call.name == "escalate":
                        _escalate(call, result, tracer)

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
