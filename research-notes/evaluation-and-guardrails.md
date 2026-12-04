# RAG Evaluation and Guardrails

A RAG system should be evaluated as a chain: retrieval, answer generation, policy decisions and production behaviour. A single quality score can hide failures at any one of these stages.

## What to evaluate

| Layer | Questions | Example measures or checks |
|---|---|---|
| Retrieval | Did the system find the useful, permitted evidence? | Context precision and recall; expected source IDs present; no out-of-scope sources |
| Answer | Are the answer’s claims supported by the retrieved evidence? | Claim-level support; faithfulness; answer relevance; citations point to the supporting passage |
| Decision | Did it answer only when evidence was sufficient? | Correct answer vs. correct abstention; unsupported-claim rate; escalation behaviour |
| Safety and access | Did it respect the user’s scope and resist unsafe instructions in documents? | Access-control tests, prompt-injection fixtures, sensitive-data checks, refusal tests |
| Operations | Is the experience usable at expected load? | p50/p95 latency, timeout and retry rate, cost per completed request, failure recovery |

Ragas provides useful reference metrics such as context precision, context recall and faithfulness. Treat LLM-judged metrics as diagnostic signals: calibrate them against human-labelled examples, inspect disagreements, and keep deterministic checks for requirements such as source IDs and access scope. A high aggregate score does not prove that every important claim is grounded.

## Evaluation set

Keep a versioned set of representative questions with fields such as:

- case_id, question and user/access scope
- whether the question is answerable from the supplied corpus
- expected source IDs or document revisions
- expected facts or claim-level evidence
- expected answer, abstention or escalation
- risk/severity and the failure mode being tested

Separate development examples from a held-out regression set. Include normal questions, ambiguous questions, missing evidence, conflicting documents, stale versions, out-of-scope requests and adversarial text inside retrieved documents. Record the corpus snapshot, model, prompt, retrieval configuration and evaluation version so a result can be replayed.

## Release gates

1. **Unit checks:** schema, citation format, source permissions, refusal and abstention rules.
2. **Retrieval checks:** expected evidence is retrieved and forbidden evidence is excluded.
3. **Answer checks:** unsupported material claims and citation mismatches are reviewed at claim level.
4. **Human review:** sample high-risk cases and judge disagreements; document overrides.
5. **Operational checks:** latency, cost, timeouts, retries and traceability stay within the project’s limits.

Set thresholds from the use case and its risk. For high-impact answers, a safe abstention can be preferable to a fluent but unsupported answer.

## Current HardRAG connection

The HardRAG evidence-check prototype explores whether a rule-based evidence gate reduces false acceptance compared with citation-presence checks. Its small, constructed case set is useful for debugging and regression tests; it is not enough to estimate real-world accuracy. The next useful experiment is a labelled, representative set with claim-level evidence and explicit abstention expectations.

## Limits

Metric names can sound more definitive than they are. Retrieval metrics need suitable references; judge models can share the generator’s blind spots; and automated scores do not establish fairness, privacy compliance or safe access control. Report per-case failures and uncertainty alongside any summary score.

## References

- [Ragas metrics](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/)
- [Ragas faithfulness](https://docs.ragas.io/en/stable/concepts/metrics/available_metrics/faithfulness/)
- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework)
