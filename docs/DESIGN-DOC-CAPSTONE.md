# Capstone Design Document: RAG Quality Investigator

## 1. Problem Statement

RAG developers need a trustworthy way to investigate two narrow failure modes: a retriever does not surface useful evidence, or a language model retrieves relevant evidence but fails to use it. This project is a command-line research assistant that answers questions about those failure modes using two curated papers: *Dense Passage Retrieval for Open-Domain Question Answering* and *Lost in the Middle: How Language Models Use Long Contexts*.

For an answerable research question, the agent returns an evidence-based explanation with the source title and PDF page. If the papers cannot support the answer, it escalates and states what evidence is missing. It does not inspect a user's production system, diagnose an incident, or prescribe company-specific retrieval settings. Such recommendations require the user's documents, questions, and deployment measurements.

## 2. Architecture

The CLI accepts a question and runs a bounded, single-agent RAG workflow:

1. **Data surface and ingestion:** The fixed corpus is defined in `papers/manifest.json`. The ingestion pipeline verifies each PDF's checksum and page count, extracts page text, and creates page-bounded chunks of 160 tokens with 32-token overlap. Stable chunk IDs retain source and PDF-page metadata.
2. **Retrieval:** A normalized, local `all-MiniLM-L6-v2` embedder pinned to a model revision indexes chunks in persistent local Qdrant. BM25 keyword search runs alongside dense search; reciprocal-rank fusion combines the results.
3. **Orchestration and answer:** The OpenAI Responses API (`gpt-4.1-mini` by default) uses strict function calls in a maximum four-step search/answer/escalate loop. Answers must cite retrieved chunk IDs; the application checks citation membership and renders paper titles and PDF pages. A pattern-based preflight guardrail escalates personalized configuration or deployment-performance requests that the two papers cannot establish.
4. **Observability:** Each query gets a trace. Langfuse is used when configured; otherwise a local JSON trace is written. Remote traces redact common email, phone, and API-key patterns. Local runtime traces and evaluation artifacts may contain source passages.

The CLI is the user interface. PDF files and indexes remain local, but the query and retrieved passages are sent to OpenAI for answer generation; the optional judge also receives the answer and cited passages. Langfuse receives trace data only when configured. The benchmark below generated 40 Langfuse traces, one for each approach/case pair.

## 3. Evaluation Criteria

The paired run used 20 human-authored cases (10 answerable and 10 system-specific/unanswerable), the same `gpt-4.1-mini` model and hybrid retriever, and alternating approach order per case. The Vanilla RAG baseline retrieves once; the current agent can make multiple tool-directed searches. Results are:

| Metric | Vanilla RAG | Current agent |
| --- | ---: | ---: |
| Correct outcome | 19/20 (95%) | 20/20 (100%) |
| Citation IDs belong to retrieved results | 9/9 (100%) | 10/10 (100%) |
| Expected source cited | 9/10 (90%) | 10/10 (100%) |
| Expected source retrieved | 10/10 (100%) | 10/10 (100%) |
| Appropriate escalation | 10/10 (100%) | 10/10 (100%) |
| LLM-judge factual correctness | 7/9 (78%) | 9/10 (90%) |
| Claim-level citation support | 1/9 (11%) | 0/10 (0%) |
| LLM-judge answer correctness (factual and citation support) | 1/9 (11%) | 0/10 (0%) |
| Mean latency | 2.50 s | 2.74 s |
| P95 latency | 5.48 s | 6.60 s |
| Answer-model tokens (judge calls excluded) | 20,100 | 24,000 |

Proposed acceptance gates are at least 90% expected-source recall, 100% citation validity, at least 80%
LLM-judge correctness on answerable cases, and 100% appropriate escalation for unsupported cases. The
proposed comparison gate is a 10-point answer-correctness or escalation improvement with p95 latency and
token use each below twice the baseline. These thresholds are design targets, not course-mandated values.

The benchmark is one run over 20 questions, with 10 answerable questions. The 10 unsupported cases matched
the shared preflight guardrail and therefore did not call either answer model; equal escalation scores do not
show that the agent is better at refusing unsupported questions. Retrieval recall is scored from each
approach's returned source IDs; the agent may accumulate results from multiple searches, so its retrieval
budget is not identical to the baseline's single top-five search. Citation-ID validity checks membership,
not whether a cited passage entails each claim.

The follow-up judge asks for atomic answer claims and an exact quote plus chunk ID for every supported claim.
The evaluator checks that each quote, after whitespace normalization, occurs in the cited passage. The
agent's factual-correctness score is higher, but its claim-level citation-support score is 0/10, versus 1/9
for Vanilla RAG; combined answer correctness is therefore 0/10 versus 1/9. The judge's free-text rationales
sometimes describe answers as supported even when this independent quote check fails. The result CSV does
not preserve the individual claims and quote strings, so it is not possible to determine from this run
whether those failures reflect unsupported claims, quote formatting, or a judge extraction mismatch. A
matching quote confirms that text occurs in a cited chunk, not that it entails the claim. Consequently,
neither the positive factual-correctness difference nor the poor quote-check scores establish comparative
grounded-answer quality. The agent's p95 latency was about 20% higher and token use about 19% higher.
Treat this as a completed preliminary comparison, not a conclusive winner; the claim-level evidence and
disputed cases need manual adjudication and repeated evaluation.

The follow-up run artifacts are under `.runtime/benchmarks/2026-12-10T21-27-13Z/` and are local, not
committed. Qualitative review should also confirm that findings are framed as paper results, cite exact PDF
pages, and state what evidence is missing when escalating.

## 4. Framework Justification

The workflow uses the OpenAI Responses API directly with strict typed tool schemas rather than adding a general agent framework. The system has one agent, three fixed actions, and a small bounded loop; direct orchestration keeps control flow, citation checks, and escalation behavior explicit. This is a scope-based choice, not a measured framework bake-off.

Local Qdrant, BM25, and a pinned local embedding model support a reproducible, self-contained corpus without operating a hosted vector database. Langfuse is optional for observability, with local traces available for offline runs. A web UI and dynamic MCP tool discovery are out of scope for this release.

## Failure Analysis and Readiness

An earlier judge run exposed the main failure: the agent extrapolated DPR's experimental passage size into advice for a company's support corpus and inferred production suitability from research hardware/latency results. It incorrectly answered both questions that were expected to escalate. The pivot added a pattern-based query guardrail and stronger model instructions; the latest four-case run then passed both escalation cases. This result is encouraging but small-sample.

The capstone comparison and a follow-up claim-level citation-support check have been run. The deterministic
checks are strong, but the judge results are insufficient to establish that the agent provides better
evidence-grounded answers or to justify a final architecture choice. The project README records the initial
failure, guardrail pivot, and benchmark limitations.
