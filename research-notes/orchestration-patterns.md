# Orchestration Patterns for AI Applications

Choose orchestration to solve a real execution problem: work that outlives a request, needs a queue, must resume after failure, or needs visible coordination across steps. For low traffic and short tasks, a normal Python function is often the clearest starting point.

## Three practical starting points

| Pattern | Use it when | What you take on |
|---|---|---|
| In-process Python | Work is short, request-bound, and easy to repeat; a missed run is acceptable or handled by the caller | Few moving parts; the web process owns execution and its failure can lose in-flight work |
| Task queue, such as Celery with a broker | Requests need to enqueue work for separate workers; you need queueing, worker scaling, retries and task monitoring | Broker and worker operations, task idempotency, retry policy, queue health and deployment coordination |
| Durable workflow engine, such as Hatchet or Inngest | A job spans multiple steps, waits for external events or people, must resume after restarts, or needs workflow-level state and concurrency controls | A workflow model and another platform to operate or integrate; retries and replay still require idempotent steps and careful side-effect handling |

These are patterns, not a ranking. Celery is a distributed task queue. Hatchet and Inngest focus on durable execution and workflow-style functions. Airflow is often a better fit for scheduled data pipelines with dependencies and backfills than for each interactive application request.

## Decision questions

1. **How long can a task run?** A short retrieval and answer can remain in the API request. Long-running ingestion, evaluation batches or report generation may belong in a worker.
2. **Can a caller safely retry?** If the operation changes external state or incurs cost, use an idempotency key and make duplicate execution safe.
3. **Must it survive restarts or wait?** If it must resume after a process restart, wait for a callback or human approval, or pause for hours, durable workflow semantics can be valuable.
4. **Who needs operational visibility?** If people need to inspect a queue, see step status, replay a failed run or limit concurrency, use a tool that provides those controls.
5. **What is the measured bottleneck?** Add a queue or orchestration layer for a concrete need such as web request timeouts, burst smoothing, independent scaling or recovery—not only because the system may grow later.

## A sensible progression

- **Start with Python** for a prototype or a small, synchronous feature. Add timeouts, structured logs and clear error responses.
- **Add a task queue** when work should run outside the request or workers need independent scaling. Keep tasks small, serializable, idempotent and explicit about retryable errors.
- **Adopt durable workflows** when multi-step progress, waits, resumption, event triggers or workflow-level concurrency are now part of the product requirement.

A free or low-cost tier may be enough for an early project, but check current limits, retention, concurrency and operational requirements before relying on it. Count is only one dimension: a number of function runs says little about average duration, bursts, external API cost, data size or required recovery guarantees.

## Example: RAG document ingestion

1. Receive an upload and create an ingestion record with a unique ID.
2. Validate file type, size and access scope.
3. Extract and chunk the document.
4. Embed chunks and upsert them with source/version metadata.
5. Mark the record complete or failed, with a retry-safe error state.

For a small corpus, this can be a Python command or background task. If ingestion becomes slow or bursty, move the steps to a worker queue. If it later needs pause/resume, callbacks, human review or reliable replay across several external services, model it as a durable workflow. At every stage, keep the ingestion ID stable so a retry does not create duplicate or cross-scope records.

## Applying this to my portfolio projects

- **HardRAG and AKI-RAG:** keep a request/response path simple while testing retrieval and evidence checks. Consider background jobs for corpus ingestion or large evaluation runs.
- **Local RAG:** a local Python process is sufficient for experimentation unless a specific reliability or concurrency need emerges.
- **Lashing calculator:** calculation requests should remain fast and deterministic; queue only genuinely long-running exports or batch workloads.

The technology choice should follow observed workload and failure needs. Measure task duration, request timeouts, queue depth, retries, duplicate side effects and recovery time before changing the architecture.

## References

- [Celery introduction](https://docs.celeryq.dev/en/stable/getting-started/introduction.html)
- [Celery task retries](https://docs.celeryq.dev/en/stable/userguide/tasks.html#retrying)
- [Inngest durable execution](https://www.inngest.com/docs/learn/inngest-functions)
- [Inngest concurrency](https://www.inngest.com/docs/guides/concurrency)
- [Hatchet documentation](https://docs.hatchet.run/)
- [Apache Airflow concepts](https://airflow.apache.org/docs/apache-airflow/stable/core-concepts/overview.html)
