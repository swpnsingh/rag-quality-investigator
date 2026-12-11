# Release 1 Implementation Plan

## Goal

Build a developer support agent for **troubleshooting RAG answer quality**. It answers questions about why a RAG system missed a relevant passage or failed to use evidence it retrieved. It searches two lab papers and cites the paper and PDF page for each finding. When the papers cannot establish an answer, it explains what evidence is missing. This applies the workflow in the [Release 1 proposal](PROPOSAL-RELEASE-1.md) to RAG developer support.

The first demo runs locally from the command line. A single query goes through the Lab 1 agentic workflow, calls the configured Lab 2 research retriever, and produces a response. Langfuse records that run. Labs 4 and 5 guide agent evaluation, and CI builds the project and runs smoke tests. Dynamic MCP tool discovery is a candidate for the next release.

## Starting documents and demo cases

- [Dense Passage Retrieval for Open-Domain Question Answering](papers/dense-passage-retrieval.pdf) covers dense retrieval and comparison with BM25.
- [Lost in the Middle](papers/lost-in-the-middle.pdf) covers how the position of relevant information in a long input can affect model performance.
- Use the [paper manifest](papers/manifest.json) to identify the exact PDF versions used in the demo and evaluation.

| Example query | Expected behavior |
| --- | --- |
| “My retriever found the right passage, but the model missed it. Could its position in the prompt matter?” | Explain the finding from *Lost in the Middle* and cite the relevant PDF page. Frame it as a possible cause that the developer can check. |
| “What chunk size should I use for my company’s support docs?” | Explain that the papers provide insufficient evidence to choose a size for that corpus. Identify the need for representative documents and questions to compare chunk sizes. |

Use these examples to draft your own evaluation cases. Record the expected finding and the supporting page for each answerable query. For an unanswerable query, record what evidence would be needed.

## Build order

| Step | What to build | How to tell it works |
| --- | --- | --- |
| **1. Prepare the two-paper corpus** | Use the PDFs listed in the manifest. Give each paper a stable source ID and record the two starter test cases. | Each paper has a stable ID and each case has a documented expected outcome. |
| **2. Build retrieval using Lab 2** | Index the documents. Create one read-only search function that returns relevant passages with their source IDs, titles, and PDF page numbers. | The answerable question retrieves the expected passage and its page. |
| **3. Connect the Lab 1 agent** | Give the agent the configured retriever. Have it return an outcome, an answer or escalation reason, and any supporting source references. Check that each cited source and page matches a passage returned by retrieval. | A single command runs each question. The first response cites the expected source. The second explains the evidence gap or recommends escalation. |
| **4. Add Langfuse tracing** | Create one trace per query and record orchestration, retrieval, and synthesis, along with elapsed time and errors. | Open a demo trace and find the retrieved source IDs, the agent’s outcome, and the timing of each step. |
| **5. Evaluate the agent using Labs 4 and 5** | Extend the two starter cases into a small set of human-authored support questions with expected outcomes and evidence. Record answer correctness, citation support, and appropriate escalation per case. Use retrieval results and traces to diagnose failures. | An evaluation run produces a report for both answerable and unanswerable cases. A failed case shows whether the expected evidence was retrieved and whether the agent used it correctly. |
| **6. Add the CI/CD build** | Set up CI to run the build and two deterministic smoke cases on proposed changes. Use fixed retrieval and model responses for the smoke cases so they run without live API credentials. Run the live agent evaluation separately and save its results. | CI passes with the expected response shapes and fails when a required citation or escalation outcome is deliberately broken in a smoke case. |

## Decisions to make before building

- **Lab implementation and model access.** Review the Lab 1 and Lab 2 patterns before choosing a framework or model. Use the labs as design references and write new capstone code, consistent with the original plan's coursework constraint.
- **Course requirements.** The earlier plan included a scored baseline comparison and a larger evaluation. Confirm whether the course still requires either for the simplified release before finalizing the scope.

## Using this plan with Spec Kit

Start with one feature, **Support query to cited answer or escalation**. Use the proposal and the expected behaviors in this plan as inputs to `$speckit-specify`. Use the build order as input to `$speckit-plan`, then use `$speckit-tasks` to turn the steps into work items. Review those outputs before starting implementation.
