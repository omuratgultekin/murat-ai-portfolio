# GPU Sharing and Governance on Kubernetes

This anonymized reference design draws on my HPE presales and enablement work with Keycloak OIDC, namespace quotas and shared GPUs. The example uses a hypothetical enterprise AI platform. The quota values and acceptance checks are illustrative.

## Decision

Give researchers a shared GPU pool for exploratory work and reserve dedicated capacity for workloads that need predictable performance or stronger isolation. Decide which workloads may share a device before choosing the scheduling mechanism.

| Workload | Allocation choice | What to verify |
| --- | --- | --- |
| Short notebooks and exploratory jobs | NVIDIA time slicing in a shared pool for workloads with compatible trust and performance requirements. | A time-slice replica is a scheduling unit. It does not guarantee a share of GPU memory or fault isolation. |
| Serving with predictable capacity needs | A dedicated GPU, or a supported MIG profile when smaller isolated capacity fits the model. | Measure model memory use and tail latency with the actual profile and request load. |
| Long training runs or workloads with incompatible trust requirements | Dedicated capacity selected by node policy. | Submit shared and dedicated jobs side by side to demonstrate that routing rules keep them on the intended pools. |

## Identity, quotas and operations

- **Identity:** Map Keycloak OIDC groups to project roles through Kubernetes RBAC. Confirm that team members can submit jobs in their project namespace and cannot inspect another team's resources or secrets. Keep service account privileges separate from human access.
- **Allocation:** Give each namespace a quota for the GPU resource advertised by the device plugin. Teams use the shared or dedicated resource name selected for their workload. Restrict access to the dedicated pool through admission policy and verify it with test requests. A node selector alone is a placement hint under a user's control.
- **Monitoring:** Track GPU utilization, GPU memory where telemetry is available, job queue time and quota denials. Count shared slots and dedicated devices separately so the usage report does not equate virtual replicas with physical GPUs. Review persistent contention with team owners before increasing replica counts.

## Example quota

This quota caps the namespace at two shared scheduling slots. It assumes the NVIDIA device plugin advertises the resource as nvidia.com/gpu.shared. Confirm the advertised resource name before applying it.

```yaml
apiVersion: v1
kind: ResourceQuota
metadata:
  name: shared-gpu-slots
  namespace: research-sandbox
spec:
  hard:
    requests.nvidia.com/gpu.shared: "2"
```

## Proof of concept checks

1. **Enforcement:** In a pool with sufficient capacity, submit two jobs requesting one shared slot each and leave both active. Submit a third pod in the same namespace and check that admission rejects it for exceeding the quota. Release a slot and repeat the request.
2. **Isolation:** Using two project identities, show that each can operate in the correct namespace. Verify that the shared identity cannot submit a workload to the dedicated pool, even if its pod spec requests that placement.
3. **Capacity decision:** Measure notebook wait time and serving p95 latency under concurrent use. When a serving workload misses its stated latency target, repeat it on a dedicated device or compatible MIG profile before changing the sharing policy.

## References

- [Kubernetes Resource Quotas](https://kubernetes.io/docs/concepts/policy/resource-quotas/)
- [NVIDIA GPU time slicing and isolation](https://docs.nvidia.com/datacenter/cloud-native/gpu-operator/24.3.0/gpu-sharing.html)
