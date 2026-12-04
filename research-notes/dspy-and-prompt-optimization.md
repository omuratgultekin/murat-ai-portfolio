# DSPy | Prompt Optimization or Fine Tuning for RFP Answers?

This research note extends my AKI‑RAG work. The task is to turn retrieved RFP passages into a short answer, a list of supporting passage IDs and a decision to answer or abstain. The exercise describes how I would compare the methods using synthetic RFP examples. It does not report an optimization run.

## What the optimization changes

| Approach | What changes | Evidence needed before choosing it |
| --- | --- | --- |
| Handwritten prompt | The instruction and optional examples are chosen manually. | Establish a repeatable baseline with a fixed model and retrieval setup. |
| DSPy MIPROv2 | DSPy proposes instructions and few-shot examples and searches combinations according to a metric. The task model’s weights stay fixed. | Check whether improvements survive on held-out documents and whether the extra prompt tokens fit the latency and cost budget. |
| DSPy BootstrapFinetune | DSPy runs a teacher program, can filter traces using a metric, and uses the resulting examples to fine tune the student LM through a supported training backend. | Check whether a smaller student meets the evidence and abstention targets after counting teacher, review and training costs. |

A saved MIPROv2 program stores the selected instructions and demonstrations for future runs. BootstrapFinetune produces a program configured to use the fine tuned LM. The teacher can be a stronger model or a stronger program. Its outputs still need to be checked against the evidence before they become examples for the student.

## Example of a training or evaluation row

| Field | Value |
| --- | --- |
| Question | Can the platform use an external OIDC identity provider? |
| Passage ID and text | ID-07: The deployment supports external OpenID Connect identity providers. |
| Expected answer | Yes, external OIDC identity providers are supported. |
| Expected evidence | ID-07 |
| Expected abstention | No |

Pair this example with a nearby question for which the passages are insufficient: “Which OIDC providers were certified?” The correct outcome is abstention. General support and a named certification are different claims.

## Comparison design

1. **Split by document family.** Put different RFPs in train, development and final test splits. Keep template variants together. Use training examples for demonstrations or teacher traces and the development split to select configurations. Reserve the final test split for the comparison.
2. **Control the input.** Use the same retrieved passages for every method. Compare the small model with its handwritten prompt, the same small model with MIPROv2, and the fine tuned version of that student. Score the teacher separately as a reference point. Then rerun the chosen setup with live retrieval to measure end to end behavior.
3. **Score the decision and the evidence.** Track supported answer rate, incorrect answers, correct abstentions and unnecessary abstentions separately. Treat a citation to a relevant document as insufficient unless the cited passage supports the specific claim. Review a sample by hand before trusting the metric to select prompts or traces.
4. **Compare the costs.** Record optimizer or training cost once, then inference time and input and output tokens per request. Estimate cost for the expected volume as setup cost plus inference and review cost. Decisions should use measured quality at that volume.

I would start with the handwritten prompt and MIPROv2 on the same model. I would evaluate a fine tuned student if recurring volume, latency or cost makes the training investment plausible and the available examples cover the failure cases.

## References

- [DSPy MIPROv2](https://dspy.ai/current/deep-dive/optimizers/miprov2/)
- [DSPy BootstrapFinetune](https://dspy.ai/current/api/optimizers/BootstrapFinetune/)
- [AKI‑RAG project](../projects/aki-rag-rfp/README.md)
- [HardRAG evidence checks](../projects/hardrag-research/README.md)
