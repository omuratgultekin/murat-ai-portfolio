# AI Governance for a Hospital Policy Assistant

This academic case study grew out of Walsh College DBA work on AI strategy and organizational risk. It examines a hypothetical hospital network and uses synthetic scenarios.

## Decision for the executive team

Approve a limited, read-only pilot of a RAG assistant for internal administrative policy questions. Staff can ask about onboarding, training or procurement and open the source policy. The pilot uses approved policy documents with named owners and effective dates. The pilot charter excludes patient records, clinical advice and automated decisions. Questions outside the approved scope go to the appropriate human team.

Compare the pilot with the existing policy search workflow. Measure time to locate the correct policy, answer quality and total cost per correctly resolved question. Include reviewer time, platform and compute charges, and the ongoing cost of updating documents.

## What could go wrong?

| Risk and interaction | Control | Accountable owner and evidence |
| --- | --- | --- |
| A correct quote from an expired policy creates an operational error. | Index approved versions only. Display dates and links. When versions conflict, send the question to the document owner. | Policy owner. Version inventory and tests for superseded documents. |
| A document crosses a staff access boundary. Audit logs could also capture restricted queries. | Apply document permissions at retrieval, use approved logging fields, and review access to the logs separately. | Security and privacy lead. Role based access tests and a log access review. |
| A fluent answer makes an unsupported rule sound authoritative. Night staff may have less access to a reviewer. | Require source evidence for each policy claim, give an escalation path at every shift, and sample answers across roles and shifts. | Operations lead. Claim review results and response times by shift. |
| The model saves search time but increases review overhead or creates a dependency on one vendor. | Compare the full cost with the current workflow. Keep source search available as the fallback and document how to replace the model. | Finance and platform leads. Cost per correct resolution, fallback exercise and service cost review. |

## Pilot gates

1. **Before access:** Record the purpose and exclusions, approve the document inventory and owners, name the incident contact, and demonstrate that source access matches the staff role.
2. **Before expansion:** Review 50 labelled policy questions spanning departments, shifts, stale sources and questions that should be escalated. An illustrative threshold is at least 48 of 50 correct responses, counting correct escalations as success. Review 20 separate access scenarios and require zero unauthorized disclosures. These sample thresholds illustrate a decision rule for this pilot. They do not establish a production error rate.
3. **During operation:** Track verified resolutions and median time against the ordinary search workflow. Pause the pilot after a confirmed access incident or clinical advice outside scope. Assign an owner to investigate, review affected records and approve resumption after retesting the control.

The executive sponsor owns the release decision. Operations, security and privacy, and the policy owners sign off on evidence in their areas. Finance reviews whether the savings justify the operating and review costs. The decision record captures the model version, document snapshot, evidence, outstanding risks and next review date.

## Reference

- [NIST AI Risk Management Framework](https://www.nist.gov/itl/ai-risk-management-framework) informs the governance, risk identification, measurement and response in this case.
