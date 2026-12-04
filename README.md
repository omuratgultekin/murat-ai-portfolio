# Murat's AI and Cloud Portfolio

I'm Özgür Murat Gültekin, a London-based solutions architect with 25 years in enterprise IT, including customer-facing presales and solution architecture. I work across AI, enterprise RAG, cloud, Kubernetes and MLOps, and bring ideas from customer discovery through architecture, demos and proofs of concept.

This portfolio brings together academic projects, technical prototypes, research notes and anonymized architecture case studies. Each project page describes its scope and limitations so readers can distinguish experiments from production experience.

## Featured projects

| Project | Focus | Context |
|---|---|---|
| [AKI-RAG](projects/aki-rag-rfp/README.md) | Question answering over RFP documents using Chroma, ColBERTv2 and DSPy. | Stanford XCS224U project |
| [HardRAG API](https://github.com/omuratgultekin/hardrag-api) | FastAPI prototype for applying validation checks to RAG outputs. | Independent prototype |
| [CNN Transfer Learning](projects/cnn-transfer-learning/README.md) | Controlled comparison of training from scratch and transfer learning at three label budgets. | Academic experiment; executed notebook included |
| [AI Governance Case Study](projects/ai-governance-case-study/README.md) | Risk register and release criteria for a hospital policy assistant. | Academic case study using a synthetic scenario |
| [Minimal RAG](projects/minimal-rag/README.md) | Compact document-QA prototype with GTE-ModernColBERT-v1 retrieval and FLAN-T5 Base generation. | Technical prototype |
| [Local RAG on Apple Silicon](projects/local-llm-rag/README.md) | Ollama experiments on an M1 Max, with a plan for comparing evidence use and latency. | Local model experiments |
| [Heart Disease NN from Scratch](projects/heart-disease-nn/README.md) | NumPy neural network from scratch validated against TensorFlow/Keras on the UCI Cleveland dataset, with hyperparameter sweeps and fairness analysis. | Academic experiment; executed notebook included |

## Architecture and research

- [HardRAG Evidence Checks](projects/hardrag-research/README.md) — Reproducible comparison of citation presence and structured evidence checks on synthetic cases.
- [RAG Evaluation and Guardrails](research-notes/evaluation-and-guardrails.md) — Evaluation sets, claim-level evidence, abstention and release checks.
- [DSPy Prompt Optimization and Fine Tuning](research-notes/dspy-and-prompt-optimization.md) — A comparison plan for MIPROv2 and BootstrapFinetune on RFP answers.
- [Orchestration Patterns for AI Applications](research-notes/orchestration-patterns.md) — Choosing between in-process Python, a task queue and durable workflows.
- [Kubeflow, MLflow and KServe](enterprise-case-studies/kubeflow-mlflow-kserve.md) — An anonymized MLOps design for model lineage, promotion and rollback on Kubernetes.
- [GPU Sharing and Governance](enterprise-case-studies/gpu-sharing-and-governance.md) — Kubernetes GPU allocation with namespace quotas, identity controls and pilot acceptance checks.

## How I work

1. Start with the user or business problem and define what a useful outcome would look like.
2. Select an architecture that fits the data, security, operational and cost constraints.
3. Demonstrate the approach with a PoC and make its evidence, limitations and next decision clear.

## Education

[AI learning roadmap](education/learning-roadmap.md) connects my Oxford, Stanford, UT Austin and Walsh College studies to projects and research.

## Current focus

Build a representative, claim-labelled evaluation set for HardRAG, including answerable, conflicting-evidence and abstention cases. Then test whether decisions can be replayed from stored source snapshots. I will publish results after the experiment and evidence are validated.
