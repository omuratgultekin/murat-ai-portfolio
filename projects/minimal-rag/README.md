# Minimal RAG | Document Question Answering

In 2025, I built a small RAG prototype around a focused question: can a compact text generator answer from a short list of retrieved passages? The prototype paired LightOn’s GTE‑ModernColBERT‑v1 retriever with Google’s FLAN‑T5 Base generator. This portfolio page documents the architecture and an evaluation design using synthetic examples.

## Architecture

| Stage | Component | What to capture |
| --- | --- | --- |
| Ingest | Split documents into passages and keep their source IDs with the text. | Corpus snapshot, passage boundaries and document IDs. |
| Retrieve | Use GTE‑ModernColBERT‑v1 to rank passages with token level late interaction. | Top passage IDs, scores and ranking cutoff. |
| Generate | Give FLAN‑T5 Base the question and limited context from the retrieved passages. | Input actually visible to the model, answer text and model identifier. |
| Evaluate | Compare the answer against reference evidence and check whether it should have declined. | Missing source, unsupported answer, incorrect value or correct abstention. |

The purpose of using a compact generator was to explore a setup where the quality of retrieval and the size of the context mattered. A strong retrieval score still leaves a separate question: did the answer use the passage correctly?

## A concrete example

| Passage ID | Synthetic document excerpt |
| --- | --- |
| OPS-017 | High-priority support requests are acknowledged within two business hours. |
| OPS-021 | Standard support requests are acknowledged within one business day. |

For “How quickly are high-priority support requests acknowledged?”, the reference answer is “within two business hours,” supported by OPS-017. For “When will a high-priority request be resolved?”, the correct outcome is insufficient evidence. Acknowledgement and resolution are different obligations. This pair checks whether a plausible-looking source actually answers the question.

## Evaluation design

1. Run the same answerable and unanswerable questions with a lexical baseline and GTE‑ModernColBERT‑v1. Keep the passage boundaries, top-k and generator fixed. Score whether the reference passage appears among the returned results.
2. Run the same generator with the reference passage supplied directly. If the answer is still wrong with this context, improving retrieval alone cannot fix it.
3. Score answer correctness, source support and correct abstention separately. Compare the retrieved passages with the text actually sent to the generator, because a relevant passage can be lost when the input is truncated.

This page records the model choices and evaluation proposal. No speed or accuracy figures are reported.

## References and related work

- [LightOn GTE‑ModernColBERT‑v1 model card](https://huggingface.co/lightonai/GTE-ModernColBERT-v1)
- [Google FLAN‑T5 Base model card](https://huggingface.co/google/flan-t5-base)
- [HardRAG evidence checks](../hardrag-research/README.md) explores a follow-up question: how should a system inspect the sources behind a generated answer?
