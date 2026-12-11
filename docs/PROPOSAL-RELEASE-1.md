# Customer Support Research Agent

## Release 1 proposal

Build a research agent that takes a user’s support question, retrieves relevant evidence from a small, curated support knowledge base, and returns an answer with citations. When the available evidence is insufficient, the agent explains what is missing or recommends escalation.

```mermaid
flowchart LR
    Q["User query"] --> A["Agentic workflow<br/>Lab 1"]
    A --> R["Research RAG<br/>Lab 2"]
    R --> S["Evidence synthesis"]
    S --> O["Cited answer or escalation"]
    A -.-> L["Langfuse tracing"]
    R -.-> L
    S -.-> L
```

## Changes from the original proposal

| Original proposal | Release 1 |
| --- | --- |
| Customer support incident | Accept a plain-language user query. Include product version, error text, or symptoms when the user supplies them. |
| Research orchestrator | Use the **Lab 1 agentic workflow** to interpret the query, request evidence, and decide whether enough evidence exists to answer. |
| Dynamic MCP tool discovery | Move MCP tool discovery to the next stage. Release 1 uses a configured retriever. |
| Support resolver and corrective RAG | Use **Lab 2 Research RAG** to retrieve passages from curated support documentation and return source references to the agent. |
| Evidence synthesis | Produce a cited answer or an escalation recommendation. Use **Langfuse** from the Observability Lab to trace the agent, retrieval, and synthesis steps. [Langfuse tracing documentation](https://langfuse.com/docs/observability/data-model) |
| RAG evaluation and agent evaluation | Use methods from **Labs 4 and 5** to evaluate the agent end to end. Check answer correctness, citation support, and whether the agent escalates appropriately. Use retrieval results to diagnose failures. |
| No automated build | Add a **CI/CD build workflow** that builds the project and runs a smoke test against fixed fixtures on proposed changes. |

## Release 1 acceptance criteria

- An answerable support query produces a response with citations to the retrieved sources.
- A query the knowledge base cannot answer produces a clear explanation of what is missing or an escalation recommendation.
- A demo run shows the agent, retrieval, and synthesis steps in a single Langfuse trace.
- An evaluation run records outcomes for answerable and unanswerable queries. CI runs the build and a repeatable smoke test.
