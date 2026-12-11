# RAG Quality Investigator

A command-line research agent for developers troubleshooting retrieval-augmented generation (RAG) answer
quality. It searches two attributed research papers and returns an evidence-based answer with paper and PDF
page citations, or explains why the papers cannot establish an answer.

The project is a new implementation of the Release 1 plan. It uses a pinned local sentence-transformer
embedding model, local Qdrant dense retrieval, BM25 keyword retrieval fused with reciprocal rank fusion,
and OpenAI `gpt-4.1-mini` for the bounded agent workflow. The paper corpus is fixed by
[`papers/manifest.json`](papers/manifest.json); PDFs are checksum-verified before indexing.

## Setup

Python 3.12 or newer is required.

```bash
python3.12 -m venv .venv
.venv/bin/python -m pip install -r requirements.txt
cp .env.example .env
```

Set `OPENAI_API_KEY` in `.env` for `ask` and `evaluate`. On first use, the local embedding model is
downloaded and the papers are indexed in `.runtime/qdrant`. The downloaded model, index, traces, and
evaluation results are local runtime data and are excluded from Git.

```bash
.venv/bin/python -m rag_quality_agent doctor
.venv/bin/python -m rag_quality_agent ask "Could a relevant passage's position in the prompt affect the answer?"
.venv/bin/python -m rag_quality_agent ask "What chunk size should I use for my company's support docs?"
.venv/bin/python -m rag_quality_agent evaluate
.venv/bin/python -m rag_quality_agent evaluate --judge
.venv/bin/python -m rag_quality_agent benchmark --judge
.venv/bin/python -m rag_quality_agent ui
.venv/bin/python -m rag_quality_agent smoke
.venv/bin/python -m pytest -q
```

The first example asks whether position could be a contributing factor; the second asks for corpus-specific
advice the two papers cannot establish. An answer includes the paper title and exact PDF page. Unsupported
citations are rejected, and an answer with no retrieved citation is escalated.
Personalized recommendations about chunking or retrieval configuration, and predictions about a specific
deployment's latency, hardware, or budget, are escalated because these papers do not evaluate the user's system.

`evaluate` runs the small authored case set with the OpenAI agent. Add `--judge` to also grade answered cases
against their expected findings and cited passage text; judge requests incur additional API usage. The
deterministic `smoke` command uses fixed retrieval/model fixtures, needs no API key or downloaded model, and
is what CI runs.

`benchmark --judge` compares the bounded agent with a single-pass Vanilla RAG baseline on the shared
20-case set in `evals/benchmark_cases.jsonl`. It uses the same hybrid retriever and answer model for both
approaches, records per-case quality and latency/token usage, and writes `results.csv`, `performance.csv`,
`raw-runs.json`, and `summary.json` to a timestamped directory under `.runtime/benchmarks/`. The judge makes
additional OpenAI calls. If Langfuse is configured, each approach's run is traced there.

`ui` starts a local web interface at `http://127.0.0.1:8501`. The Ask view runs one research question and
shows its outcome, answer or escalation, cited source titles, PDF pages, and passage text. The Benchmarks
view reads existing files under `.runtime/benchmarks/`; it never launches a benchmark. Set `OPENAI_API_KEY`
in `.env` to use Ask. Traces appear as a link when remote tracing is configured, or as a local trace viewer
link otherwise.

## Tracing

Set both `LANGFUSE_PUBLIC_KEY` and `LANGFUSE_SECRET_KEY` in `.env` to send one trace per query. Set
`LANGFUSE_BASE_URL` for another Langfuse region or a self-hosted instance. Without keys, traces are saved
locally under `.runtime/traces`; `--local-trace` forces local tracing. The CLI prints a Langfuse trace URL
when remote tracing is configured. The trace tree includes the agent, each generation, retrieval, synthesis,
elapsed time, and errors. Common emails, phone numbers, and API-key patterns are redacted before remote
traces are sent. Local trace and evaluation files contain source passages and should be treated as project
data.

## Evaluation outputs

`evals/cases.jsonl` contains answerable and unanswerable research questions with expected source IDs and
reference findings. An evaluation writes `results.csv`, `raw-runs.json`, and `summary.json` into a timestamped
directory under `.runtime/evals/`. It records outcome correctness, citation validity, expected-source
coverage, retrieval recall, escalation appropriateness, and (when requested) LLM-judged answer correctness.

## Failure Analysis

The first four-case LLM-judge run found that the agent answered both questions that should have been
escalated. It generalized DPR's experimental passage size into a recommendation for company support
documentation and inferred production latency/hardware suitability from paper results. Citations were
valid, but the conclusions were unsupported; answer correctness was 2/4 and appropriate escalation was 0/2.

The pivot added a preflight guardrail for personalized configuration and deployment-performance questions,
plus explicit model instructions not to transfer experimental results to an unevaluated system. In the
latest four-case run, expected outcomes and escalation were correct in all applicable cases; the judge
marked both answered cases correct.

A follow-up 20-case paired benchmark compared the bounded agent with the one-pass Vanilla RAG baseline.
Both had 100% retrieval recall and appropriate escalation; all unsupported questions were stopped by the
shared preflight guardrail. The agent selected the expected outcome in 20/20 cases versus 19/20 for Vanilla
RAG, and cited an expected source in 10/10 answerable cases versus 9/10. The claim-level judge marked
factual correctness at 9/10 for the agent and 7/9 for Vanilla RAG, but its stricter citation-support check
passed 0/10 and 1/9 respectively. That check requires a judge-identified exact quote for every answer claim
and verifies that each quote appears in a cited passage. The saved results do not include the individual
claims and quotes, so the low scores cannot distinguish unsupported claims from quote-generation or
matching failures. They are a warning, not proof that every answer lacked evidence. In this single run,
the agent also used 24,000 versus 20,100 tokens and had a 6.60 versus 5.48 second p95 latency. The
comparison does not establish that the agent produces better evidence-grounded answers. See
[`docs/DESIGN-DOC-CAPSTONE.md`](docs/DESIGN-DOC-CAPSTONE.md) for full metrics and limitations.

## Sources and scope

See [`docs/SOURCES.md`](docs/SOURCES.md) for paper attribution and license notices and
[`docs/IMPLEMENTATION-PLAN-RELEASE-1.md`](docs/IMPLEMENTATION-PLAN-RELEASE-1.md) for the agreed build
plan. Dynamic MCP discovery, user uploads, a web UI, and a large production-scale benchmark are out of scope.
