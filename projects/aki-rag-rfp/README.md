# AKI-RAG for RFP Question Answering

**Context:** Stanford XCS224U coursework project.

A presales team answering a request for proposal (RFP) must find supporting passages across long technical documents. This project explored retrieval augmented generation for that task.

## Approach

- Used PDF documents as the knowledge source and Chroma for document storage and retrieval.
- Explored ColBERTv2 for passage retrieval and DSPy for structuring the language model workflow.
- Focused on how retrieved evidence could help a reviewer check a proposed answer.

## Evaluation

A useful evaluation checks whether retrieval finds relevant passages and whether each answer is supported by the retrieved text. This page documents the project scope, architecture and evaluation approach.
