# Decisions

## 2026-12-10 — Initial project scope

| Decision | Choice | Reason |
| --- | --- | --- |
| Project | `rag-quality-investigator` | New sibling project for the Release 1 plan; existing projects remain unchanged. |
| Corpus | The two papers in `papers/manifest.json`, copied unchanged from the Lab 2 starter | The implementation plan names these two papers as the initial source of truth; both are CC BY 4.0. |
| Retrieval | Local embedded Qdrant dense retrieval + BM25, fused with reciprocal rank fusion | Explicitly selected by the project owner to follow the Lab 2 research retriever while remaining a local CLI application. |
| Chunking | Page-bounded 160-token windows with 32-token overlap | Explicitly confirmed Lab 2 default; preserves PDF page citations and avoids crossing page boundaries. |
| Embeddings | Normalized `sentence-transformers/all-MiniLM-L6-v2`, pinned to revision `1110a243fdf4706b3f48f1d95db1a4f5529b4d41`, device auto | Explicitly confirmed Lab 2 default. Model weights are downloaded locally on first use. |
| Answer model | OpenAI Responses API, `gpt-4.1-mini` by default | Explicitly selected by the project owner; requires an OpenAI API key. |
| Evaluation | Small authored evaluation set plus two deterministic fixture smoke cases in CI | Explicitly selected plan scope; no larger scored baseline comparison in this release. |
| Tracing | One trace per query, Langfuse when configured and local JSON otherwise | Required by the implementation plan; no credentials are copied into the new project. |

## Not included in this release

- Dynamic MCP tool discovery.
- A web UI or document-upload flow; the research corpus is fixed by the manifest.
- A larger course-required baseline comparison unless the course owner later requests it.
- Automatic answers to questions that require evidence beyond the two papers.
