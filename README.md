# Murat's AI Portfolio

I'm Özgür Murat Gültekin, a London-based AI and cloud solutions architect. My work spans enterprise RAG, MLOps and Kubernetes, with a background in customer discovery, presales architecture and proofs of concept.

## Selected work

| Project | What it explores |
|---|---|
| [AKI-RAG](projects/aki-rag-rfp/README.md) | Question answering over RFP documents. A Stanford XCS224U project using Chroma, ColBERTv2 and DSPy. |
| [HardRAG API](https://github.com/omuratgultekin/hardrag-api) | A FastAPI prototype for applying validation checks to RAG outputs. |
| [CNN Transfer Learning](projects/cnn-transfer-learning/README.md) | A controlled experiment comparing training from scratch with transfer learning at three label budgets. Includes an executed notebook. |
| [AI Governance Case Study](projects/ai-governance-case-study/README.md) | An academic case study with a risk register and release criteria for an internal hospital policy assistant. |
| [Minimal RAG](projects/minimal-rag/README.md) | A compact document QA prototype with GTE‑ModernColBERT‑v1 retrieval and FLAN‑T5 Base generation. |
| [Local RAG on Apple Silicon](projects/local-llm-rag/README.md) | Ollama experiments on an M1 Max and a repeatable plan for comparing evidence use and latency. |

## Research and enterprise architecture

- [HardRAG Evidence Checks](projects/hardrag-research/README.md) — A reproducible comparison of citation presence and structured evidence checks on synthetic cases.
- [RAG Evaluation and Guardrails](research-notes/evaluation-and-guardrails.md) — A layered approach to evaluation sets, claim-level evidence, abstention and release checks.
- [DSPy Prompt Optimization and Fine Tuning](research-notes/dspy-and-prompt-optimization.md) — A comparison plan for MIPROv2 and BootstrapFinetune on RFP answers.
- [Orchestration Patterns for AI Applications](research-notes/orchestration-patterns.md) — When to use in-process Python, a task queue or durable workflows.
- [Kubeflow, MLflow and KServe](enterprise-case-studies/kubeflow-mlflow-kserve.md) — An anonymized MLOps design for model lineage, promotion and rollback on Kubernetes.
- [GPU Sharing and Governance](enterprise-case-studies/gpu-sharing-and-governance.md) — GPU allocation on Kubernetes with namespace quotas, identity controls and pilot acceptance checks.

## Education

[AI learning roadmap](education/learning-roadmap.md) connects my Oxford, Stanford, UT Austin and Walsh College studies to projects and research.

## Work in progress

- Build a representative, claim-labelled evaluation set for HardRAG, including answerable, conflicting-evidence and abstention cases; then test whether decisions can be replayed from stored source snapshots.
