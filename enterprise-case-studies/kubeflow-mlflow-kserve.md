# Enterprise MLOps | From Training Run to Model Serving

This anonymized reference design draws on my enterprise AI architecture and enablement work at HPE. It describes a proof of concept for an internal support ticket classifier and uses illustrative release checks.

## The platform decision

A data science team needs a repeatable way to train a model, document its performance and hand it to a platform team for deployment on Kubernetes. An operator must be able to trace any served prediction to an approved model version and restore the previous release if that version fails.

```mermaid
flowchart TD
    A["Kubeflow training and evaluation"] --> B["MLflow model registry"]
    B --> C{"Release review"}
    C -->|Approved| D["KServe staging endpoint"]
    C -->|Needs work| A
    D -->|Contract and load checks pass| E["Production route"]
    D -->|Checks fail| B
```

## Responsibilities and release evidence

| Component | Responsibility | Evidence to hand to the next team |
| --- | --- | --- |
| Kubeflow Pipelines | Run data preparation, training and evaluation as a repeatable workflow. | Pipeline run ID, data snapshot reference, code commit, model artifact and evaluation report. |
| MLflow | Capture experiment metrics and associate a registered model version with the originating run. | Version, run ID, comparison with the incumbent and approval record. |
| Release automation | Resolve the approved version to the artifact understood by the chosen serving runtime. | Versioned artifact URI, artifact digest, image digest and input schema. |
| KServe | Host the model behind a Kubernetes inference endpoint. | Endpoint readiness, request contract results, latency, error rate and running release ID. |

The registry may use an alias to make reviews easier. The serving manifest records a specific version and an immutable artifact location so that changing the alias cannot silently change deployed model bytes. Check the exported artifact format against the serving runtime in staging. The model package logged by the trainer and the artifact format expected by the runtime can differ.

## Proof of concept acceptance

1. **Traceability.** Starting from the endpoint release ID, locate the exact artifact digest, model version, training run, evaluation report and reviewer. Reconcile the digest with the artifact that staging loaded.
2. **Promotion.** Keep the existing model as the comparison point. Review macro F1 and per class recall on a fixed holdout, then check the input contract and measure p95 latency and error rate under an agreed load. Record the decision before changing the production route.
3. **Recovery.** Keep the previous approved endpoint ready during promotion. Simulate a failing candidate by sending contract requests to staging. Restore the previous route if post release checks break and verify the previous release ID with a known input.

**Design tradeoff:** Three components provide explicit ownership and traceability, with extra work to operate the registry, artifact store and deployment automation. For this proof of concept, the first milestone is one fully traceable release and a rollback rehearsal before onboarding further teams.

## References

- [Kubeflow Pipelines overview](https://www.kubeflow.org/docs/components/pipelines/overview/)
- [MLflow Model Registry](https://mlflow.org/docs/latest/registry/)
- [KServe documentation](https://kserve.github.io/website/)
