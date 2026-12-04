# Local RAG on Apple Silicon

In 2025 I explored document question answering on a Mac with an M1 Max using Ollama. I tried gpt-oss 20B and Gemma 3 at 12B and 27B. This page records the setup and defines a repeatable follow-up experiment with synthetic documents. Historical latency and answer-quality measurements are unavailable.

## What I wanted to learn

Can a local machine answer questions about documents and let the user check the source? The design keeps document ingestion, retrieval and generation on the machine. It returns short answers with a source ID and can decline to answer when the supplied context is insufficient.

Treat retrieval and generation as separate steps. The retriever receives a question and returns matching passages with stable IDs. Ollama receives the question and those passages. The review uses the cited passages to check what the answer claims. For offline use, install the models and any dependencies before disconnecting. The Ollama documentation describes how to disable cloud features.

## A small repeatable exercise

Use this synthetic corpus to inspect behavior before trying a larger collection.

| Source | Passage |
| --- | --- |
| UK-03 | Standard delivery to mainland UK addresses takes five business days. |
| EU-07 | Standard delivery to EU addresses takes eight business days. |
| RET-02 | UK returns must be initiated within 30 calendar days. |

| Question | Expected answer | Required source |
| --- | --- | --- |
| How long does delivery to a mainland UK address take? | Five business days | UK-03 |
| What is the deadline to start a UK return? | 30 calendar days | RET-02 |
| Do UK returns include prepaid postage? | Insufficient evidence | none |

1. **Check generation separately.** Pass the same three passages to each locally installed model. Ask it to answer using only the passages and cite a source ID, or return “Insufficient evidence” if the passages do not support an answer.
2. **Check the whole pipeline.** Run the questions through the local retriever. Save the top passages, their order and the final answer. A missed passage points to retrieval. An unsupported answer despite a relevant passage points to generation or answer validation.
3. **Compare under the same conditions.** Keep the prompt, corpus, context length and output limit fixed. Record the exact model tag and quantization, whether the model was already loaded, and wall time for each run.

## What to record

| Measure | How I would score it |
| --- | --- |
| Retrieval coverage | For answerable questions, whether the required source appears in the returned passages. |
| Cited answer quality | Whether the answer is correct and its source actually supports the claim. |
| Abstention | Whether the model reports insufficient evidence for the postage question. |
| Latency and memory | Wall time for cold and warm runs, with observed memory pressure on the Mac. |

Report the three question outcomes alongside timings. The exercise is a diagnostic starting point. A larger evaluation needs more questions, lookalike passages and questions with no answer in the corpus.

## Reference

- [Ollama FAQ and local operation](https://docs.ollama.com/faq)
